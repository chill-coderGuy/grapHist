import glob, json, os, re, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import skew
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_ORGANS = "./results/a3_pannuke_per_organ.json"
OUT_E7 = "./results/e7_mlp_ablation.json"
MLP_SEEDS = [0, 1, 2]

PANNUKE_ORGANS = [
    "Adrenal_gland", "Bile-duct", "Bladder", "Breast", "Cervix", "Colon",
    "Esophagus", "HeadNeck", "Kidney", "Liver", "Lung", "Ovarian",
    "Pancreatic", "Prostate", "Skin", "Stomach", "Testis", "Thyroid", "Uterus",
]
_ORGAN_NORM = [(re.sub(r"[^a-z0-9]", "", o.lower()), o) for o in PANNUKE_ORGANS]


def parse_organ(filename, graph_obj=None):
    key = re.sub(r"[^a-z0-9]", "", filename.lower())
    hits = [orig for norm, orig in _ORGAN_NORM if norm in key]
    if len(hits) == 1:
        return hits[0]
    for attr in ("tissue", "organ", "tissue_type"):
        val = getattr(graph_obj, attr, None)
        if val is not None:
            return str(val)
    return filename.split("_")[0]


def compute_node_struct_9d(g):
    """Exact 9-d node struct features from option1_nucls.py (vectorized)."""
    n = g.x.shape[0]
    ei = g.edge_index.numpy()
    ea = g.edge_attr.numpy().reshape(-1).astype(np.float32) if getattr(g, "edge_attr", None) is not None else None
    A = np.zeros((n, n), dtype=np.int32)
    D = np.zeros((n, n), dtype=np.float32)
    Dc = np.zeros((n, n), dtype=np.int32)
    if ei.shape[1] > 0:
        m = ei[0] != ei[1]
        u, v = ei[0][m], ei[1][m]
        A[u, v] = 1
        A = ((A + A.T) > 0).astype(np.int32)
        if ea is not None:
            d = ea[m]
            np.add.at(D, (u, v), d); np.add.at(Dc, (u, v), 1)
            np.add.at(D, (v, u), d); np.add.at(Dc, (v, u), 1)
    D = np.where(Dc > 0, D / np.maximum(Dc, 1), 0.0)
    deg = A.sum(axis=1).astype(np.float32)
    A2 = A @ A
    two_tri = (A2 * A).sum(axis=1).astype(np.float32)
    clust = np.where(deg >= 2, two_tri / np.maximum(deg * (deg - 1.0), 1.0), 0.0)
    mean_nbr_deg = np.where(deg > 0, (A @ deg) / np.maximum(deg, 1.0), 0.0)
    mean_cn = np.where(deg > 0, two_tri / np.maximum(deg, 1.0), 0.0)

    mean_d = np.zeros(n, dtype=np.float32); std_d = np.zeros(n, dtype=np.float32)
    min_d = np.zeros(n, dtype=np.float32); max_d = np.zeros(n, dtype=np.float32)
    max_cn = np.zeros(n, dtype=np.float32)
    for v in range(n):
        nbrs = np.flatnonzero(A[v])
        if len(nbrs) > 0:
            ds = D[v, nbrs]
            mean_d[v], std_d[v], min_d[v], max_d[v] = ds.mean(), ds.std(), ds.min(), ds.max()
            max_cn[v] = A2[v, nbrs].max()
    return np.stack([deg, mean_d, std_d, min_d, max_d, clust, mean_cn, max_cn, mean_nbr_deg], axis=1)


TOPO_IDX, DIST_IDX = [0, 5, 6, 7, 8], [1, 2, 3, 4]


class ClassifierMLP(nn.Module):
    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def fit_eval_mlp_fold(X_tr, y_tr, g_tr, X_te, y_te, classes, seed, max_epochs=50, patience=8, bs=1024, lr=1e-3):
    """Balanced-CE MLP with strictly group-disjoint inner-10% val early stopping on Macro F1."""
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    n_classes = len(classes)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    in_tr, in_va = next(gss.split(X_tr, y_tr, g_tr))

    mu = X_tr[in_tr].mean(0, keepdims=True)
    sd = X_tr[in_tr].std(0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    Z_tr = torch.from_numpy(((X_tr[in_tr] - mu) / sd).astype(np.float32)).to(DEVICE)
    Z_va = torch.from_numpy(((X_tr[in_va] - mu) / sd).astype(np.float32)).to(DEVICE)
    Z_te = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(DEVICE)
    Y_tr = torch.from_numpy(y_tr[in_tr].astype(np.int64)).to(DEVICE)
    y_va_np = y_tr[in_va]

    counts = np.bincount(y_tr[in_tr], minlength=n_classes).astype(np.float32)
    weights = np.where(counts > 0, len(in_tr) / (n_classes * np.maximum(counts, 1.0)), 0.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(DEVICE))

    model = ClassifierMLP(X_tr.shape[1], n_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    best_val, best_sd, no_imp = -1.0, None, 0
    n_tr = Z_tr.size(0)
    eff_bs = min(bs, max(64, n_tr // 10))

    @torch.no_grad()
    def predict(Zt):
        model.eval()
        preds = [model(Zt[i:i + 4096]).argmax(dim=1).cpu().numpy() for i in range(0, len(Zt), 4096)]
        return np.concatenate(preds)

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for i in range(0, n_tr, eff_bs):
            idx = perm[i:i + eff_bs]
            opt.zero_grad(); loss_fn(model(Z_tr[idx]), Y_tr[idx]).backward(); opt.step()
        sched.step()
        val_f1 = f1_score(y_va_np, predict(Z_va), labels=classes, average="macro", zero_division=0)
        if val_f1 > best_val + 1e-4:
            best_val = val_f1
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_sd)
    pred_te = predict(Z_te)
    te_f1 = float(f1_score(y_te, pred_te, labels=classes, average="macro", zero_division=0) * 100.0)
    del Z_tr, Z_va, Z_te, Y_tr, model
    return te_f1, pred_te


def summarize_mlp(name, configs, splits, y, groups, classes, seeds):
    print(f"\n=== E7 NONLINEAR MLP: {name} (seeds={seeds}) ===")
    res = {}
    for cname, feat in configs:
        fold_means = []
        for tr_i, te_i in splits:
            seed_scores = [fit_eval_mlp_fold(feat[tr_i], y[tr_i], groups[tr_i], feat[te_i], y[te_i], classes, s)[0] for s in seeds]
            fold_means.append(float(np.mean(seed_scores)))
        arr = np.array(fold_means)
        res[cname] = {"mean": round(float(arr.mean()), 2), "std": round(float(arr.std()), 2), "folds": [round(float(v), 4) for v in arr]}
        print(f"  {cname:24s} | Macro F1: {arr.mean():5.2f} ± {arr.std():4.2f} | folds={[round(float(v), 2) for v in arr]}")

    base = np.array(res["Frozen H only (512-d)"]["folds"])
    deltas = {}
    for k in res:
        if k.startswith("Frozen H +"):
            d = np.array(res[k]["folds"]) - base
            passed = bool((d.mean() >= 1.0) and (d.mean() > 2.0 * d.std()))
            deltas[k] = {"delta_mean": round(float(d.mean()), 2), "delta_std": round(float(d.std()), 2), "pass_gate": passed}
            print(f"  Paired delta ({k} - H): {d.mean():+.2f} ± {d.std():.2f} -> {'PASS GATE' if passed else 'FAIL GATE'}")
    return {"configs": res, "deltas": deltas}


# -------------------- 1. PANNUKE (A.3 PER-ORGAN + A.2 E7 MLP) --------------------

def run_pannuke():
    print("\nLoading cached PanNuke 40x graphs + embeddings...")
    folds = ["fold_1", "fold_2", "fold_3"]
    Xs, Hs, Ss, ys, organs, patch_ids, fold_idx = [], [], [], [], [], [], []
    pid = 0
    for fi, fold in enumerate(folds):
        pts = sorted(glob.glob(f"./data/graph-pannuke/data/{fold}/*.pt"))
        for fp in pts:
            stem = os.path.splitext(os.path.basename(fp))[0]
            g = torch.load(fp, map_location="cpu", weights_only=False)
            z = np.load(f"./embs/pannuke/{fold}/{stem}.npz")
            lbl = z["labels"].astype(np.int64)
            n = len(lbl)
            Xs.append(g.x.numpy().astype(np.float32))
            Hs.append(z["embedding"].astype(np.float32))
            Ss.append(compute_node_struct_9d(g))
            ys.append(lbl)
            organs.extend([parse_organ(stem, g)] * n)
            patch_ids.extend([pid] * n)
            fold_idx.extend([fi] * n)
            pid += 1

    X, H, S = np.vstack(Xs), np.vstack(Hs), np.vstack(Ss)
    y = np.concatenate(ys)
    organs = np.array(organs)
    patch_ids = np.array(patch_ids)
    fold_idx = np.array(fold_idx)
    classes = sorted(np.unique(y).tolist())
    uniq_organs = sorted(np.unique(organs).tolist())
    print(f"PanNuke loaded: {len(y):,} cells | {len(uniq_organs)} organs: {uniq_organs}")

    splits = [(np.flatnonzero(fold_idx != i), np.flatnonzero(fold_idx == i)) for i in range(3)]
    configs = [
        ("Raw X only (96-d)",     X),
        ("Raw X + Struct (9-d)",  np.hstack([X, S])),
        ("Frozen H only (512-d)", H),
        ("Frozen H + Topo (5-d)", np.hstack([H, S[:, TOPO_IDX]])),
        ("Frozen H + Dist (4-d)", np.hstack([H, S[:, DIST_IDX]])),
        ("Frozen H + Both (9-d)", np.hstack([H, S])),
    ]

    # --- TASK A.3: Exact E2 Linear LogReg Per-Organ Breakdown ---
    print("\n=== TASK A.3: PanNuke Per-Organ Breakdown of E2 (Pan-Trained LogReg) ===")
    preds_by_cfg = {}
    overall_lr = {}
    for cname, feat in configs:
        oof = np.zeros_like(y)
        fold_f1s = []
        for tr_i, te_i in splits:
            clf = Pipeline([
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000, class_weight="balanced", random_state=0)),
            ])
            clf.fit(feat[tr_i], y[tr_i])
            p = clf.predict(feat[te_i])
            oof[te_i] = p
            fold_f1s.append(f1_score(y[te_i], p, labels=classes, average="macro", zero_division=0) * 100.0)
        preds_by_cfg[cname] = oof
        overall_lr[cname] = {"mean": round(float(np.mean(fold_f1s)), 2), "std": round(float(np.std(fold_f1s)), 2)}
        print(f"  [Pan] {cname:22s}: {np.mean(fold_f1s):5.2f} ± {np.std(fold_f1s):4.2f}%")

    organ_rows = {}
    print(f"\n{'Organ':16s} | {'Cells':6s} | {'Cls':3s} | {'MinSup':6s} | {'X':5s} | {'H':5s} | {'+Topo':6s} | {'+Dist':6s} | {'+Both':6s} | {'d(Both-H)':9s}")
    print("-" * 92)
    for org in uniq_organs:
        m = organs == org
        yo = y[m]
        present = sorted(np.unique(yo).tolist())
        min_sup = int(min((yo == c).sum() for c in present))
        scores = {}
        for cname, _ in configs:
            # Evaluate fold-averaged Macro F1 over classes present in this organ
            ff = []
            for fi in range(3):
                mf = m & (fold_idx == fi)
                if mf.sum() == 0:
                    continue
                pres_f = sorted(np.unique(y[mf]).tolist())
                ff.append(f1_score(y[mf], preds_by_cfg[cname][mf], labels=pres_f, average="macro", zero_division=0) * 100.0)
            scores[cname] = round(float(np.mean(ff)), 2)
        d_both = round(scores["Frozen H + Both (9-d)"] - scores["Frozen H only (512-d)"], 2)
        organ_rows[org] = {"cells": int(m.sum()), "n_classes": len(present), "min_class_support": min_sup, "scores": scores, "delta_both_minus_H": d_both}
        print(f"{org:16s} | {m.sum():6d} | {len(present):3d} | {min_sup:6d} | {scores['Raw X only (96-d)']:5.2f} | "
              f"{scores['Frozen H only (512-d)']:5.2f} | {scores['Frozen H + Topo (5-d)']:6.2f} | "
              f"{scores['Frozen H + Dist (4-d)']:6.2f} | {scores['Frozen H + Both (9-d)']:6.2f} | {d_both:+8.2f}")

    with open(OUT_ORGANS, "w") as f:
        json.dump({"overall_logreg": overall_lr, "per_organ": organ_rows}, f, indent=2)
    print(f"Saved A.3 per-organ breakdown -> {OUT_ORGANS}")

    # --- TASK A.2 (E7): PanNuke Nonlinear MLP ---
    e7_pan = summarize_mlp("PanNuke 40x (3-fold)", configs, splits, y, patch_ids, classes, MLP_SEEDS)
    return e7_pan


# -------------------- 2. NUCLS (A.2 E7 MLP) --------------------

def run_nucls():
    pt_files = sorted(glob.glob("./data/graph-nucls/data/*.pt"))
    emb_files = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob("./embs/nucls/**/*.npz", recursive=True)}
    Xs, Hs, Ss, ys, slides = [], [], [], [], []
    for fp in pt_files:
        name = os.path.splitext(os.path.basename(fp))[0]
        g = torch.load(fp, map_location="cpu", weights_only=False)
        z = np.load(emb_files[name])
        lbl = z["labels"].astype(np.int64)
        Xs.append(g.x.numpy().astype(np.float32))
        Hs.append(z["embedding"].astype(np.float32))
        Ss.append(compute_node_struct_9d(g))
        ys.append(lbl)
        slides.extend([name.split("_id-")[0]] * len(lbl))

    X, H, S = np.vstack(Xs), np.vstack(Hs), np.vstack(Ss)
    y, groups = np.concatenate(ys), np.array(slides)
    classes = sorted(np.unique(y).tolist())
    splits = list(StratifiedGroupKFold(n_splits=5).split(H, y, groups))
    configs = [
        ("Raw X only (96-d)",     X),
        ("Raw X + Struct (9-d)",  np.hstack([X, S])),
        ("Frozen H only (512-d)", H),
        ("Frozen H + Topo (5-d)", np.hstack([H, S[:, TOPO_IDX]])),
        ("Frozen H + Dist (4-d)", np.hstack([H, S[:, DIST_IDX]])),
        ("Frozen H + Both (9-d)", np.hstack([H, S])),
    ]
    return summarize_mlp("NuCLS (5-fold slide-grouped CV)", configs, splits, y, groups, classes, MLP_SEEDS)


# -------------------- 3. BRACS (A.2 E7 MLP) --------------------

def extract_bracs_stats(g):
    x_np = g.x.numpy().astype(np.float32)
    x_mean = x_np.mean(axis=0)
    n = x_np.shape[0]
    ei = g.edge_index.numpy()
    ea = g.edge_attr.numpy().reshape(-1).astype(np.float32) if getattr(g, "edge_attr", None) is not None else None
    if ei.shape[1] > 0:
        keep = ei[0] != ei[1]
        u, v = ei[0][keep], ei[1][keep]
        ea_k = ea[keep] if ea is not None else None
        a, b = np.minimum(u, v), np.maximum(u, v)
        _, first = np.unique(a.astype(np.int64) * n + b.astype(np.int64), return_index=True)
        eu, ev = a[first], b[first]
        ed = ea_k[first] if ea_k is not None else np.zeros(len(eu), dtype=np.float32)
    else:
        eu = ev = np.empty(0, dtype=np.int64); ed = np.empty(0, dtype=np.float32)
    m = len(eu)
    sz = np.array([np.log1p(n), np.log1p(m)], dtype=np.float32)
    if m == 0 or n < 2:
        return x_mean, sz, np.zeros(9, dtype=np.float32), np.zeros(6, dtype=np.float32)
    A = sp.csr_matrix((np.ones(2 * m, dtype=np.float32), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    A2 = A @ A
    two_tri = np.asarray(A2.multiply(A).sum(axis=1)).ravel()
    wedges = deg * (deg - 1.0)
    vw = wedges > 0
    avg_clust = float((two_tri[vw] / wedges[vw]).mean()) if vw.any() else 0.0
    trans = float(two_tri.sum() / wedges.sum()) if wedges.sum() > 0 else 0.0
    mean_ecn = float(two_tri.sum() / (2.0 * m))
    du, dv = deg[eu], deg[ev]
    dsym = np.concatenate([du, dv]); vsym = np.concatenate([dv, du])
    assort = float(np.corrcoef(dsym, vsym)[0, 1]) if dsym.std() > 1e-6 else 0.0
    p10, p90 = np.percentile(deg, [10, 90])
    tp = np.nan_to_num(np.array([deg.mean(), deg.std(), float(skew(deg)) if deg.std() > 1e-6 else 0.0,
                                 p10, p90, avg_clust, trans, mean_ecn, assort], dtype=np.float32))
    d_sum = np.zeros(n, dtype=np.float32); np.add.at(d_sum, eu, ed); np.add.at(d_sum, ev, ed)
    nmd = d_sum[deg > 0] / deg[deg > 0]
    dp10, dp50, dp90 = np.percentile(ed, [10, 50, 90])
    ds = np.nan_to_num(np.array([ed.mean(), ed.std(), dp10, dp50, dp90, nmd.std() if len(nmd) > 1 else 0.0], dtype=np.float32))
    return x_mean, sz, tp, ds


def run_bracs():
    df = pd.read_csv("./data/graph-bracs/metadata.csv").reset_index(drop=True)
    wsi = df["sample_id"].apply(lambda s: "_".join(s.split("_")[:2])).values
    y = LabelEncoder().fit_transform(df["label"].values)
    classes = sorted(np.unique(y).tolist())

    H_all = np.stack([np.load(f"./embs/bracs/{sid}.npy").astype(np.float32) for sid in df["sample_id"]])
    Xs, Szs, Tps, Dss = [], [], [], []
    for _, r in df.iterrows():
        p1 = os.path.join("./data", r["graph_path"])
        fp = p1 if os.path.exists(p1) else os.path.join("./data/graph-bracs/data", f"{r['sample_id']}.pt")
        xm, sz, tp, ds = extract_bracs_stats(torch.load(fp, map_location="cpu", weights_only=False))
        Xs.append(xm); Szs.append(sz); Tps.append(tp); Dss.append(ds)
    X_all, Sz_all, Tp_all, Ds_all = np.vstack(Xs), np.vstack(Szs), np.vstack(Tps), np.vstack(Dss)

    splits = list(StratifiedGroupKFold(n_splits=5).split(H_all, y, wsi))
    configs = [
        ("Raw X mean (96-d)",       X_all),
        ("Frozen H only (512-d)",   H_all),
        ("Frozen H + Size (2-d)",   np.hstack([H_all, Sz_all])),
        ("Frozen H + Topo (9-d)",   np.hstack([H_all, Tp_all])),
        ("Frozen H + Size + Topo",  np.hstack([H_all, Sz_all, Tp_all])),
        ("Frozen H + Dist (6-d)",   np.hstack([H_all, Ds_all])),
        ("Frozen H + All (17-d)",   np.hstack([H_all, Sz_all, Tp_all, Ds_all])),
    ]
    return summarize_mlp("BRACS 7-class (5-fold WSI-grouped CV, all 4,493 ROIs)", configs, splits, y, wsi, classes, MLP_SEEDS)


def main():
    t0 = time.time()
    os.makedirs("./results", exist_ok=True)
    e7 = {
        "mlp_seeds": MLP_SEEDS,
        "pannuke": run_pannuke(),
        "nucls": run_nucls(),
        "bracs": run_bracs(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_E7, "w") as f:
        json.dump(e7, f, indent=2)
    print(f"\nSaved E7 nonlinear MLP results -> {OUT_E7} ({e7['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
