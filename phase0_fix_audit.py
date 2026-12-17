import glob, json, os, platform, sys, torch
import numpy as np
import torch_geometric
import sklearn
import scipy
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, precision_recall_fscore_support

CKPT_PATH = "./checkpoints/graphist.pt"
PT_ROOT = "./data/graph-pannuke/data"
EMB_ROOT = "./embs/pannuke"
FOLDS = ["fold_1", "fold_2", "fold_3"]
CLASS_NAMES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
STRUCT_NAMES = [
    "degree", "mean_dist", "std_dist", "min_dist", "max_dist",
    "local_clustering", "mean_edge_cn", "max_edge_cn", "mean_nbr_degree",
]

# 1. Environment pin (for Kaggle parity)
print("=== 1. ENVIRONMENT VERSIONS (PIN FOR KAGGLE) ===")
print(f"Python          : {sys.version.split()[0]} ({platform.platform()})")
print(f"PyTorch         : {torch.__version__} (CUDA {torch.version.cuda})")
print(f"PyG             : {torch_geometric.__version__}")
print(f"scikit-learn    : {sklearn.__version__}")
print(f"NumPy / SciPy   : {np.__version__} / {scipy.__version__}")

# 2. Exact parameter breakdown (Fix Error #5: verify ~9.50M encoder vs 17.68M full PreModel)
print("\n=== 2. CHECKPOINT PARAMETER BREAKDOWN (graphist.pt) ===")
ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
by_prefix = {}
for k, v in sd.items():
    if torch.is_tensor(v):
        pref = k.split(".")[0]
        by_prefix[pref] = by_prefix.get(pref, 0) + v.numel()
total = sum(by_prefix.values())
for pref, cnt in sorted(by_prefix.items(), key=lambda kv: -kv[1]):
    print(f"  {pref:24s}: {cnt:10,d} ({cnt/1e6:5.2f}M)")
print(f"  {'TOTAL (PreModel)':24s}: {total:10,d} ({total/1e6:5.2f}M)")

# 3. Extract explicit structural node features per graph (virtual node excluded, undirected simple graph)
def compute_struct_features(g):
    n = g.x.shape[0]
    ei = g.edge_index.numpy()
    ea = g.edge_attr.numpy().reshape(-1) if getattr(g, "edge_attr", None) is not None else None

    A = np.zeros((n, n), dtype=np.int32)
    D = np.zeros((n, n), dtype=np.float32)
    D_cnt = np.zeros((n, n), dtype=np.int32)

    if ei.shape[1] > 0:
        for idx in range(ei.shape[1]):
            u, v = int(ei[0, idx]), int(ei[1, idx])
            if u == v:
                continue
            A[u, v] = 1
            A[v, u] = 1
            if ea is not None:
                d = float(ea[idx])
                D[u, v] += d; D_cnt[u, v] += 1
                D[v, u] += d; D_cnt[v, u] += 1

    D = np.where(D_cnt > 0, D / np.maximum(D_cnt, 1), 0.0)
    deg = A.sum(axis=1).astype(np.float32)
    A2 = A @ A  # common neighbors
    two_tri = (A2 * A).sum(axis=1).astype(np.float32)
    clust = np.where(deg >= 2, two_tri / np.maximum(deg * (deg - 1), 1.0), 0.0)
    mean_nbr_deg = np.where(deg > 0, (A @ deg) / np.maximum(deg, 1.0), 0.0)

    mean_d = np.zeros(n, dtype=np.float32)
    std_d = np.zeros(n, dtype=np.float32)
    min_d = np.zeros(n, dtype=np.float32)
    max_d = np.zeros(n, dtype=np.float32)
    mean_cn = np.zeros(n, dtype=np.float32)
    max_cn = np.zeros(n, dtype=np.float32)

    for v in range(n):
        nbrs = np.flatnonzero(A[v])
        if len(nbrs) > 0:
            ds = D[v, nbrs]
            mean_d[v] = ds.mean()
            std_d[v] = ds.std()
            min_d[v] = ds.min()
            max_d[v] = ds.max()
            cns = A2[v, nbrs]
            mean_cn[v] = cns.mean()
            max_cn[v] = cns.max()

    return np.stack([deg, mean_d, std_d, min_d, max_d, clust, mean_cn, max_cn, mean_nbr_deg], axis=1)

print("\n=== 3. LOADING PANNUKE 40x + COMPUTING STRUCTURAL NODE FEATURES ===")
fold_data = []
for fold in FOLDS:
    Xs, Hs, Ss, ys, orgs = [], [], [], [], []
    for pt_fp in sorted(glob.glob(os.path.join(PT_ROOT, fold, "*.pt"))):
        name = os.path.splitext(os.path.basename(pt_fp))[0]
        org = name.rsplit("_", 2)[0]
        g = torch.load(pt_fp, weights_only=False)
        z = np.load(os.path.join(EMB_ROOT, fold, f"{name}.npz"))
        Xs.append(g.x.numpy().astype(np.float32))
        Hs.append(z["embedding"].astype(np.float32))
        Ss.append(compute_struct_features(g))
        ys.append(z["labels"].astype(np.int64))
        orgs.extend([org] * len(z["labels"]))
    fold_data.append({
        "X": np.vstack(Xs),
        "H": np.vstack(Hs),
        "S": np.vstack(Ss),
        "y": np.concatenate(ys),
        "org": np.array(orgs),
    })

def eval_linear_3fold(get_feat, organ_filter=None):
    f1s, bals, accs = [], [], []
    per_cls_p, per_cls_r, per_cls_f = [], [], []
    for i in range(3):
        tr_idx = [j for j in range(3) if j != i]
        def filt(d):
            if organ_filter is None:
                return get_feat(d), d["y"]
            m = d["org"] == organ_filter
            return get_feat(d)[m], d["y"][m]

        tr_parts = [filt(fold_data[j]) for j in tr_idx]
        X_tr = np.vstack([p[0] for p in tr_parts])
        y_tr = np.concatenate([p[1] for p in tr_parts])
        X_te, y_te = filt(fold_data[i])

        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(
                solver="lbfgs", C=1.0, max_iter=2000,
                class_weight="balanced", random_state=0,
            )),
        ])
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        f1s.append(f1_score(y_te, pred, average="macro"))
        bals.append(balanced_accuracy_score(y_te, pred))
        accs.append(accuracy_score(y_te, pred))
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, labels=range(5), zero_division=0)
        per_cls_p.append(p); per_cls_r.append(r); per_cls_f.append(f)

    return {
        "f1": np.array(f1s), "bal": np.array(bals), "acc": np.array(accs),
        "cls_p": np.array(per_cls_p), "cls_r": np.array(per_cls_r), "cls_f": np.array(per_cls_f),
    }

configs = [
    ("Struct only (9-d)",    lambda d: d["S"]),
    ("Raw X only (96-d)",    lambda d: d["X"]),
    ("Raw X + Struct",       lambda d: np.hstack([d["X"], d["S"]])),
    ("Frozen H only (512-d)",lambda d: d["H"]),
    ("Frozen H + Struct",    lambda d: np.hstack([d["H"], d["S"]])),
]

results = {}
for split_name, org in [("Pan-cancer", None), ("Breast-only", "Breast")]:
    print(f"\n=== 4. STRUCTURAL FEATURE F1 CHECK — {split_name.upper()} (Exact main_cell.py Probe) ===")
    res_split = {}
    for cname, fn in configs:
        r = eval_linear_3fold(fn, organ_filter=org)
        res_split[cname] = r
        print(f"  {cname:22s} | Macro F1: {r['f1'].mean()*100:5.2f} ± {r['f1'].std()*100:4.2f} | BalAcc: {r['bal'].mean()*100:5.2f} | Acc: {r['acc'].mean()*100:5.2f}")

    d_h = (res_split["Frozen H + Struct"]["f1"] - res_split["Frozen H only (512-d)"]["f1"]) * 100
    d_x = (res_split["Raw X + Struct"]["f1"] - res_split["Raw X only (96-d)"]["f1"]) * 100
    print(f"  Paired delta (H+S vs H): {d_h.mean():+.2f} ± {d_h.std():.2f} pts (per-fold: {[round(float(x), 2) for x in d_h]})")
    print(f"  Paired delta (X+S vs X): {d_x.mean():+.2f} ± {d_x.std():.2f} pts (per-fold: {[round(float(x), 2) for x in d_x]})")

    print(f"\n  Per-class breakdown ({split_name}: Frozen H -> Frozen H + Struct):")
    r0, r1 = res_split["Frozen H only (512-d)"], res_split["Frozen H + Struct"]
    for c_idx, c_name in enumerate(CLASS_NAMES):
        p0, p1 = r0["cls_p"][:, c_idx].mean()*100, r1["cls_p"][:, c_idx].mean()*100
        rc0, rc1 = r0["cls_r"][:, c_idx].mean()*100, r1["cls_r"][:, c_idx].mean()*100
        f0, f1 = r0["cls_f"][:, c_idx].mean()*100, r1["cls_f"][:, c_idx].mean()*100
        print(f"    {c_name:13s} | Prec: {p0:5.2f} -> {p1:5.2f} ({p1-p0:+.2f}) | Rec: {rc0:5.2f} -> {rc1:5.2f} ({rc1-rc0:+.2f}) | F1: {f0:5.2f} -> {f1:5.2f} ({f1-f0:+.2f})")
    results[split_name] = {k: {m: v[m].tolist() for m in v} for k, v in res_split.items()}

os.makedirs("./results", exist_ok=True)
with open("./results/phase0_struct_f1_check.json", "w") as f:
    json.dump({"params": by_prefix, "struct_f1": results}, f, indent=2)
print("\nSaved ./results/phase0_struct_f1_check.json")
