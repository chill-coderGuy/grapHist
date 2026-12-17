import glob, json, os, torch
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, precision_recall_fscore_support

PT_DIR = "./data/graph-nucls/data"
EMB_DIR = "./embs/nucls"
SPLIT_DIR = "./data/graph-nucls/splits"
CLASS_NAMES = [
    "Lymphocyte", "Macrophage", "Non-TIL Stromal", "Other Nucleus",
    "Plasma Cell", "Tumor (Mitotic)", "Tumor (Non-Mitotic)",
]

def compute_struct_features(g):
    n = g.x.shape[0]
    ei = g.edge_index.numpy()
    ea = g.edge_attr.numpy().reshape(-1) if getattr(g, "edge_attr", None) is not None else None
    A = np.zeros((n, n), dtype=np.int32)
    D = np.zeros((n, n), dtype=np.float32)
    Dc = np.zeros((n, n), dtype=np.int32)
    if ei.shape[1] > 0:
        for idx in range(ei.shape[1]):
            u, v = int(ei[0, idx]), int(ei[1, idx])
            if u == v:
                continue
            A[u, v] = 1; A[v, u] = 1
            if ea is not None:
                d = float(ea[idx])
                D[u, v] += d; Dc[u, v] += 1
                D[v, u] += d; Dc[v, u] += 1
    D = np.where(Dc > 0, D / np.maximum(Dc, 1), 0.0)
    deg = A.sum(axis=1).astype(np.float32)
    A2 = A @ A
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
            mean_d[v], std_d[v], min_d[v], max_d[v] = ds.mean(), ds.std(), ds.min(), ds.max()
            cns = A2[v, nbrs]
            mean_cn[v], max_cn[v] = cns.mean(), cns.max()
    return np.stack([deg, mean_d, std_d, min_d, max_d, clust, mean_cn, max_cn, mean_nbr_deg], axis=1)

TOPO_IDX, DIST_IDX = [0, 5, 6, 7, 8], [1, 2, 3, 4]

Xs, Hs, Ss, ys, slides = [], [], [], [], []
mismatches = 0
pt_files = sorted(glob.glob(os.path.join(PT_DIR, "*.pt")))
emb_files = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(EMB_DIR, "**", "*.npz"), recursive=True)}

for fp in pt_files:
    name = os.path.splitext(os.path.basename(fp))[0]
    assert name in emb_files, f"Missing embedding for {name}"
    g = torch.load(fp, weights_only=False)
    z = np.load(emb_files[name])
    lbl_g = g.labels.numpy().astype(np.int64)
    lbl_z = z["labels"].astype(np.int64)
    if not np.array_equal(lbl_g, lbl_z):
        mismatches += 1
    Xs.append(g.x.numpy().astype(np.float32))
    Hs.append(z["embedding"].astype(np.float32))
    Ss.append(compute_struct_features(g))
    ys.append(lbl_z)
    slides.extend([name.split("_id-")[0]] * len(lbl_z))

X = np.vstack(Xs); H = np.vstack(Hs); S = np.vstack(Ss)
y = np.concatenate(ys); groups = np.array(slides)
classes = sorted(np.unique(y).tolist())
print(f"\nLoaded {len(pt_files)} NuCLS graphs | {len(y):,} cells | {len(np.unique(groups))} slides | label mismatches: {mismatches}")

csv_tr = sorted(glob.glob(os.path.join(SPLIT_DIR, "fold_*_train.csv")))
if csv_tr:
    splits = []
    for i in range(1, len(csv_tr) + 1):
        tr_s = set(pd.read_csv(os.path.join(SPLIT_DIR, f"fold_{i}_train.csv"))["slide_name"].tolist())
        te_s = set(pd.read_csv(os.path.join(SPLIT_DIR, f"fold_{i}_test.csv"))["slide_name"].tolist())
        splits.append((np.flatnonzero(np.isin(groups, list(tr_s))), np.flatnonzero(np.isin(groups, list(te_s)))))
    split_label = f"OFFICIAL {len(splits)}-FOLD CSV SPLITS"
else:
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(H, y, groups))
    split_label = "5-FOLD SLIDE-GROUPED CV (StratifiedGroupKFold)"

print(f"Split mode: {split_label}")
for fi, (_, te_i) in enumerate(splits, 1):
    sup = {CLASS_NAMES[c]: int((y[te_i] == c).sum()) for c in classes}
    print(f"  Fold {fi} test ({len(te_i):5d} cells): {sup}")

configs = [
    ("Struct only (9-d)",    S),
    ("Topo only (5-d)",      S[:, TOPO_IDX]),
    ("Raw X only (96-d)",    X),
    ("Raw X + Struct (9-d)", np.hstack([X, S])),
    ("Frozen H only (512-d)",H),
    ("Frozen H + Topo (5-d)",np.hstack([H, S[:, TOPO_IDX]])),
    ("Frozen H + Dist (4-d)",np.hstack([H, S[:, DIST_IDX]])),
    ("Frozen H + Both (9-d)",np.hstack([H, S])),
]

res = {}
print(f"\n=== OPTION 1: NuCLS ({split_label}, Exact main_cell.py Probe) ===")
for cname, feat in configs:
    f1s, bals, accs, cf1s = [], [], [], []
    for tr_i, te_i in splits:
        clf = Pipeline([
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000, class_weight="balanced", random_state=0)),
        ])
        clf.fit(feat[tr_i], y[tr_i])
        pred = clf.predict(feat[te_i])
        f1s.append(f1_score(y[te_i], pred, labels=classes, average="macro", zero_division=0) * 100)
        bals.append(balanced_accuracy_score(y[te_i], pred) * 100)
        accs.append(accuracy_score(y[te_i], pred) * 100)
        _, _, f_cls, _ = precision_recall_fscore_support(y[te_i], pred, labels=classes, zero_division=0)
        cf1s.append(f_cls * 100)
    res[cname] = {"f1": np.array(f1s), "bal": np.array(bals), "acc": np.array(accs), "cls_f1": np.array(cf1s)}
    print(f"  {cname:22s} | Macro F1: {np.mean(f1s):5.2f} ± {np.std(f1s):4.2f} | BalAcc: {np.mean(bals):5.2f} | Acc: {np.mean(accs):5.2f}")

base = res["Frozen H only (512-d)"]["f1"]
for k in ["Frozen H + Topo (5-d)", "Frozen H + Dist (4-d)", "Frozen H + Both (9-d)"]:
    d = res[k]["f1"] - base
    passed = (d.mean() >= 1.0) and (d.mean() > 2.0 * d.std())
    tag = "PASS GATE" if passed else "FAIL GATE"
    print(f"  Paired delta ({k} - H): {d.mean():+.2f} ± {d.std():.2f} pts (per-fold: {[round(float(v),2) for v in d]}) -> {tag}")

print("\nPer-class F1 (Frozen H -> H+Topo / H+Dist / H+Both):")
for ci, c in enumerate(classes):
    f0 = res["Frozen H only (512-d)"]["cls_f1"][:, ci].mean()
    ft = res["Frozen H + Topo (5-d)"]["cls_f1"][:, ci].mean()
    fd = res["Frozen H + Dist (4-d)"]["cls_f1"][:, ci].mean()
    fb = res["Frozen H + Both (9-d)"]["cls_f1"][:, ci].mean()
    print(f"  {CLASS_NAMES[c]:20s} | H={f0:5.2f} | +Topo={ft:5.2f} ({ft-f0:+.2f}) | +Dist={fd:5.2f} ({fd-f0:+.2f}) | +Both={fb:5.2f} ({fb-f0:+.2f})")

os.makedirs("./results", exist_ok=True)
with open("./results/option1_nucls.json", "w") as f:
    json.dump({"split_mode": split_label, "results": {k: {m: v[m].tolist() for m in v} for k, v in res.items()}}, f, indent=2)
print("Saved ./results/option1_nucls.json")
