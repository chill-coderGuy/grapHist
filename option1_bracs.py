import json, os, sys, time, torch
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import skew
from tqdm import tqdm
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from torch_geometric.transforms import Compose, ToUndirected
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support

sys.path.insert(0, "./src/train")
from models import build_model
from utils import NormalizeData, AddVirtualNode, set_random_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
META_CSV = "./data/graph-bracs/metadata.csv"
DATA_ROOT = "./data"
EMB_DIR = "./embs/bracs"
CKPT_PATH = "./checkpoints/graphist.pt"
NORM_JSON = "./data/tcga/normalization.json"
MAX_NODES_PER_BATCH = 15000
SEED = 0

set_random_seed(SEED)
os.makedirs(EMB_DIR, exist_ok=True)
os.makedirs("./results", exist_ok=True)

class Args:
    encoder = "acm_gin"; decoder = "acm_gin"; drop_edge_rate = 0.0
    mask_rate = 0.5; replace_rate = 0.1; num_hidden = 512; num_layers = 5
    num_heads = 4; num_out_heads = 1; num_edge_features = 1; residual = None
    attn_drop = 0.1; in_drop = 0.2; norm = None; negative_slope = 0.2
    batchnorm = False; activation = "prelu"; loss_fn = "sce"; alpha_l = 3
    concat_hidden = True; num_features = 96

def resolve_pt(row):
    p1 = os.path.join(DATA_ROOT, row["graph_path"])
    if os.path.exists(p1):
        return p1
    p2 = os.path.join("./data/graph-bracs/data", f"{row['sample_id']}.pt")
    if os.path.exists(p2):
        return p2
    raise FileNotFoundError(f"Missing BRACS graph: {p1} / {p2}")

def extract_graph_stats(g):
    """Sparse graph-level Size (2), size-invariant Topo (9), Dist (6), and raw X mean (96)."""
    x_np = g.x.numpy().astype(np.float32)
    x_mean = x_np.mean(axis=0)
    n = x_np.shape[0]
    ei = g.edge_index.numpy()
    ea = g.edge_attr.numpy().reshape(-1).astype(np.float32) if getattr(g, "edge_attr", None) is not None else None

    if ei.shape[1] > 0:
        u, v = ei[0], ei[1]
        keep = u != v
        u, v = u[keep], v[keep]
        ea_k = ea[keep] if ea is not None else None
    else:
        u = v = np.empty(0, dtype=np.int64)
        ea_k = None

    # Deduplicate to simple undirected edges (a < b)
    if len(u) > 0:
        a = np.minimum(u, v)
        b = np.maximum(u, v)
        keys = a.astype(np.int64) * n + b.astype(np.int64)
        _, first_idx = np.unique(keys, return_index=True)
        eu, ev = a[first_idx], b[first_idx]
        ed = ea_k[first_idx] if ea_k is not None else np.zeros(len(eu), dtype=np.float32)
    else:
        eu = ev = np.empty(0, dtype=np.int64)
        ed = np.empty(0, dtype=np.float32)

    m = len(eu)
    size_feat = np.array([np.log1p(n), np.log1p(m)], dtype=np.float32)

    if m == 0 or n < 2:
        topo_feat = np.zeros(9, dtype=np.float32)
        dist_feat = np.zeros(6, dtype=np.float32)
        return x_mean, size_feat, topo_feat, dist_feat

    # Symmetric sparse adjacency (binary)
    row_idx = np.concatenate([eu, ev])
    col_idx = np.concatenate([ev, eu])
    A = sp.csr_matrix((np.ones(2 * m, dtype=np.float32), (row_idx, col_idx)), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)

    deg_mean = float(deg.mean())
    deg_std = float(deg.std())
    deg_skew = float(skew(deg)) if deg_std > 1e-6 else 0.0
    deg_p10, deg_p90 = np.percentile(deg, [10, 90])

    # Exact triangle & common-neighbor stats via sparse A^2 .* A
    A2 = A @ A
    T_mat = A2.multiply(A)
    two_tri = np.asarray(T_mat.sum(axis=1)).ravel()
    wedges = deg * (deg - 1.0)
    valid_w = wedges > 0
    avg_clust = float((two_tri[valid_w] / wedges[valid_w]).mean()) if valid_w.any() else 0.0
    transitivity = float(two_tri.sum() / wedges.sum()) if wedges.sum() > 0 else 0.0
    mean_edge_cn = float(two_tri.sum() / (2.0 * m))

    # Degree assortativity across undirected edges
    du, dv = deg[eu], deg[ev]
    du_sym = np.concatenate([du, dv])
    dv_sym = np.concatenate([dv, du])
    if du_sym.std() > 1e-6:
        assort = float(np.corrcoef(du_sym, dv_sym)[0, 1])
    else:
        assort = 0.0

    # Connected component count normalized by N (fragmentation)
    n_comp = sp.csgraph.connected_components(A, directed=False, return_labels=False)
    comp_ratio = float(n_comp) / float(n)

    topo_feat = np.nan_to_num(np.array([
        deg_mean, deg_std, deg_skew, float(deg_p10), float(deg_p90),
        avg_clust, transitivity, mean_edge_cn, assort,
    ], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Physical distance stats (um) + spatial heterogeneity of node mean neighbor distance
    d_sum = np.zeros(n, dtype=np.float32)
    np.add.at(d_sum, eu, ed)
    np.add.at(d_sum, ev, ed)
    node_md = d_sum[deg > 0] / deg[deg > 0]
    node_md_std = float(node_md.std()) if len(node_md) > 1 else 0.0
    d_p10, d_p50, d_p90 = np.percentile(ed, [10, 50, 90])
    dist_feat = np.nan_to_num(np.array([
        float(ed.mean()), float(ed.std()), float(d_p10), float(d_p50), float(d_p90), node_md_std,
    ], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    return x_mean, size_feat, topo_feat, dist_feat

t0 = time.time()
df = pd.read_csv(META_CSV).reset_index(drop=True)
df["pt_path"] = [resolve_pt(r) for _, r in df.iterrows()]
df["wsi_id"] = df["sample_id"].apply(lambda s: "_".join(s.split("_")[:2]))
print(f"BRACS metadata: {len(df)} ROIs | {df['wsi_id'].nunique()} unique WSIs | splits: {df['split'].value_counts().to_dict()}")

# 1. Generate missing embeddings (exact generate_embs.py patch pipeline) + extract sparse graph stats
with open(NORM_JSON) as f:
    scale_vals = json.load(f)
transforms = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])

need_embed = [sid for sid in df["sample_id"] if not os.path.exists(os.path.join(EMB_DIR, f"{sid}.npy"))]
model = None
if need_embed:
    print(f"Generating {len(need_embed)} BRACS ROI embeddings on {DEVICE} (max {MAX_NODES_PER_BATCH} nodes/batch)...")
    model = build_model(Args()).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
else:
    print(f"All {len(df)} BRACS embeddings already cached in {EMB_DIR}.")

def flush_batch(buf_graphs, buf_sids):
    if not buf_graphs:
        return
    batch = Batch.from_data_list(buf_graphs).to(DEVICE)
    with torch.no_grad():
        h = model.embed(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        h = global_mean_pool(h, batch.batch).cpu().numpy().astype(np.float32)
    for sid, vec in zip(buf_sids, h):
        np.save(os.path.join(EMB_DIR, f"{sid}.npy"), vec)
    del batch, h

X_means, Sizes, Topos, Dists = [], [], [], []
buf_g, buf_s, buf_n = [], [], 0

for _, row in tqdm(df.iterrows(), total=len(df), desc="BRACS embed + sparse stats"):
    g = torch.load(row["pt_path"], weights_only=False)
    xm, sz, tp, ds = extract_graph_stats(g)
    X_means.append(xm); Sizes.append(sz); Topos.append(tp); Dists.append(ds)

    sid = row["sample_id"]
    if model is not None and not os.path.exists(os.path.join(EMB_DIR, f"{sid}.npy")):
        gt = transforms(g.clone())
        gn = gt.x.shape[0]
        if buf_g and (buf_n + gn > MAX_NODES_PER_BATCH):
            flush_batch(buf_g, buf_s)
            buf_g, buf_s, buf_n = [], [], 0
        buf_g.append(gt); buf_s.append(sid); buf_n += gn

if model is not None:
    flush_batch(buf_g, buf_s)
    del model
    torch.cuda.empty_cache()

H_all = np.stack([np.load(os.path.join(EMB_DIR, f"{sid}.npy")).astype(np.float32) for sid in df["sample_id"]])
X_all = np.vstack(X_means)
Sz_all = np.vstack(Sizes)
Tp_all = np.vstack(Topos)
Ds_all = np.vstack(Dists)

le = LabelEncoder()
y_all = le.fit_transform(df["label"].values)
classes = list(le.classes_)
print(f"\nLabel mapping: {dict(zip(classes, range(len(classes))))}")
print(f"Elapsed embed+stats: {time.time()-t0:.1f}s | H shape: {H_all.shape}")

tr_mask = (df["split"] == "train").values
te_mask = (df["split"] == "test").values
y_tr, y_te = y_all[tr_mask], y_all[te_mask]
wsi_tr = df.loc[tr_mask, "wsi_id"].values

def standardize(tr, te):
    mu = tr.mean(axis=0, keepdims=True)
    sd = tr.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (tr - mu) / sd, (te - mu) / sd

def eval_config(feat, splits_cv, splits_grp):
    F_tr, F_te = feat[tr_mask], feat[te_mask]

    def run_cv(splits):
        f1s, accs = [], []
        for i_tr, i_va in splits:
            Xtr_s, Xva_s = standardize(F_tr[i_tr], F_tr[i_va])
            clf = LogisticRegression(max_iter=2500, solver="lbfgs", class_weight="balanced", random_state=SEED)
            clf.fit(Xtr_s, y_tr[i_tr])
            p = clf.predict(Xva_s)
            f1s.append(f1_score(y_tr[i_va], p, average="macro") * 100)
            accs.append(accuracy_score(y_tr[i_va], p) * 100)
        return np.array(f1s), np.array(accs)

    cv_f1, cv_acc = run_cv(splits_cv)
    grp_f1, _ = run_cv(splits_grp)

    Xtr_s, Xte_s = standardize(F_tr, F_te)
    clf = LogisticRegression(max_iter=2500, solver="lbfgs", class_weight="balanced", random_state=SEED)
    clf.fit(Xtr_s, y_tr)
    pred_te = clf.predict(Xte_s)
    te_f1 = f1_score(y_te, pred_te, average="macro") * 100
    te_acc = accuracy_score(y_te, pred_te) * 100
    _, _, cls_f1, _ = precision_recall_fscore_support(y_te, pred_te, labels=range(len(classes)), zero_division=0)
    return {"cv_f1": cv_f1, "cv_acc": cv_acc, "grp_f1": grp_f1, "te_f1": te_f1, "te_acc": te_acc, "pred_te": pred_te, "cls_f1": cls_f1 * 100}

skf = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(H_all[tr_mask], y_tr))
sgkf = list(StratifiedGroupKFold(n_splits=5).split(H_all[tr_mask], y_tr, wsi_tr))

configs = [
    ("Size only (2-d)",             Sz_all),
    ("Topo only (9-d, size-inv)",   Tp_all),
    ("Dist only (6-d)",             Ds_all),
    ("Topo+Dist+Size (17-d)",       np.hstack([Sz_all, Tp_all, Ds_all])),
    ("Raw X mean (96-d)",           X_all),
    ("Frozen H only (512-d)",       H_all),
    ("Frozen H + Size (2-d)",       np.hstack([H_all, Sz_all])),
    ("Frozen H + Topo (9-d)",       np.hstack([H_all, Tp_all])),
    ("Frozen H + Size + Topo",      np.hstack([H_all, Sz_all, Tp_all])),
    ("Frozen H + Dist (6-d)",       np.hstack([H_all, Ds_all])),
    ("Frozen H + All (17-d)",       np.hstack([H_all, Sz_all, Tp_all, Ds_all])),
]

res = {}
print("\n=== OPTION 1: BRACS 7-CLASS ROI CLASSIFICATION (Exact main_patch.py Protocol) ===")
print(f"{'Feature Set':26s} | {'5-Fold CV F1':13s} | {'WSI-Grp CV F1':13s} | {'Test F1':7s} | {'Test Acc':8s}")
print("-" * 80)
for cname, feat in configs:
    r = eval_config(feat, skf, sgkf)
    res[cname] = r
    print(f"{cname:26s} | {r['cv_f1'].mean():5.2f} ± {r['cv_f1'].std():4.2f}  | {r['grp_f1'].mean():5.2f} ± {r['grp_f1'].std():4.2f}  | {r['te_f1']:6.2f}% | {r['te_acc']:6.2f}%")

# Paired gate checks + 1000-resample paired bootstrap on official 899-ROI test set
rng = np.random.default_rng(SEED)
boot_idx = rng.integers(0, len(y_te), size=(1000, len(y_te)))

def boot_delta(p_new, p_base):
    ds = [
        (f1_score(y_te[b], p_new[b], average="macro") - f1_score(y_te[b], p_base[b], average="macro")) * 100
        for b in boot_idx
    ]
    ds = np.array(ds)
    return float(ds.mean()), float(ds.std()), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))

print("\n=== PRE-REGISTERED GATE CHECKS (PASS = >= +1.00 pt AND delta > 2x std) ===")
comparisons = [
    ("Frozen H + Topo (9-d)",  "Frozen H only (512-d)"),
    ("Frozen H + Size + Topo", "Frozen H + Size (2-d)"),
    ("Frozen H + Size (2-d)",  "Frozen H only (512-d)"),
    ("Frozen H + Dist (6-d)",  "Frozen H only (512-d)"),
    ("Frozen H + All (17-d)",  "Frozen H only (512-d)"),
]
for new_k, base_k in comparisons:
    d_cv = res[new_k]["cv_f1"] - res[base_k]["cv_f1"]
    d_gr = res[new_k]["grp_f1"] - res[base_k]["grp_f1"]
    d_te = res[new_k]["te_f1"] - res[base_k]["te_f1"]
    bm, bs, lo, hi = boot_delta(res[new_k]["pred_te"], res[base_k]["pred_te"])
    pass_cv = (d_cv.mean() >= 1.0) and (d_cv.mean() > 2.0 * d_cv.std())
    pass_gr = (d_gr.mean() >= 1.0) and (d_gr.mean() > 2.0 * d_gr.std())
    pass_te = (d_te >= 1.0) and (lo > 0.0)
    print(f"  {new_k} vs {base_k}:")
    print(f"    5-Fold CV : {d_cv.mean():+.2f} ± {d_cv.std():.2f} -> {'PASS' if pass_cv else 'FAIL'} | WSI-Grp CV: {d_gr.mean():+.2f} ± {d_gr.std():.2f} -> {'PASS' if pass_gr else 'FAIL'}")
    print(f"    Test (899): {d_te:+.2f} pts (boot 95% CI [{lo:+.2f}, {hi:+.2f}]) -> {'PASS' if pass_te else 'FAIL'}")

print("\nPer-class Test F1 (Frozen H -> +Topo / +Dist / +All):")
for ci, cname in enumerate(classes):
    f0 = res["Frozen H only (512-d)"]["cls_f1"][ci]
    ft = res["Frozen H + Topo (9-d)"]["cls_f1"][ci]
    fd = res["Frozen H + Dist (6-d)"]["cls_f1"][ci]
    fa = res["Frozen H + All (17-d)"]["cls_f1"][ci]
    print(f"  {cname:6s} | H={f0:5.2f} | +Topo={ft:5.2f} ({ft-f0:+.2f}) | +Dist={fd:5.2f} ({fd-f0:+.2f}) | +All={fa:5.2f} ({fa-f0:+.2f})")

save_obj = {
    k: {m: (v[m].tolist() if isinstance(v[m], np.ndarray) else float(v[m])) for m in v if m != "pred_te"}
    for k, v in res.items()
}
with open("./results/option1_bracs.json", "w") as f:
    json.dump({"classes": classes, "results": save_obj}, f, indent=2)
print("\nSaved ./results/option1_bracs.json")
