import glob, json, os, torch
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score

N_DUMMY_SEEDS = 20
N_PERM_SEEDS = 10

def eval_floors(X_dummy_feat, y_all, splits, labels, run_perm=True):
    strat_f1, unif_f1, perm_f1 = [], [], []
    for s in range(N_DUMMY_SEEDS):
        sf, uf = [], []
        for tr_i, te_i in splits:
            d_s = DummyClassifier(strategy="stratified", random_state=s).fit(np.zeros((len(tr_i), 1)), y_all[tr_i])
            d_u = DummyClassifier(strategy="uniform", random_state=s).fit(np.zeros((len(tr_i), 1)), y_all[tr_i])
            sf.append(f1_score(y_all[te_i], d_s.predict(np.zeros((len(te_i), 1))), labels=labels, average="macro", zero_division=0) * 100)
            uf.append(f1_score(y_all[te_i], d_u.predict(np.zeros((len(te_i), 1))), labels=labels, average="macro", zero_division=0) * 100)
        strat_f1.append(np.mean(sf))
        unif_f1.append(np.mean(uf))

    if run_perm:
        for s in range(N_PERM_SEEDS):
            rng = np.random.default_rng(1000 + s)
            pf = []
            for tr_i, te_i in splits:
                y_shuf = rng.permutation(y_all[tr_i])
                clf = Pipeline([
                    ("sc", StandardScaler()),
                    ("lr", LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, class_weight="balanced", random_state=0)),
                ])
                clf.fit(X_dummy_feat[tr_i], y_shuf)
                pred = clf.predict(X_dummy_feat[te_i])
                pf.append(f1_score(y_all[te_i], pred, labels=labels, average="macro", zero_division=0) * 100)
            perm_f1.append(np.mean(pf))

    out = {
        "dummy_strat": (float(np.mean(strat_f1)), float(np.std(strat_f1))),
        "dummy_unif": (float(np.mean(unif_f1)), float(np.std(unif_f1))),
        "perm_lr": (float(np.mean(perm_f1)), float(np.std(perm_f1))) if run_perm else None,
    }
    return out

def fmt(res):
    s = f"Dummy(strat)={res['dummy_strat'][0]:5.2f}±{res['dummy_strat'][1]:.2f}% | Dummy(unif)={res['dummy_unif'][0]:5.2f}±{res['dummy_unif'][1]:.2f}%"
    if res["perm_lr"] is not None:
        s += f" | Perm-LR={res['perm_lr'][0]:5.2f}±{res['perm_lr'][1]:.2f}%"
    return s

results = {}

# --- 1. PanNuke 40x (Pan-cancer & Breast-only) ---
print("=== 1. PANNUKE 40x MEASURED FLOORS (3-fold CV) ===")
pn_H, pn_y, pn_org, pn_fold = [], [], [], []
for fi, fold in enumerate(["fold_1", "fold_2", "fold_3"]):
    for fp in sorted(glob.glob(f"./embs/pannuke/{fold}/*.npz")):
        name = os.path.splitext(os.path.basename(fp))[0]
        org = name.rsplit("_", 2)[0]
        z = np.load(fp)
        h = z["embedding"][:, :9].astype(np.float32)  # 9-d real feature marginals for exact perm-LR floor
        y = z["labels"].astype(np.int64)
        pn_H.append(h); pn_y.append(y)
        pn_org.extend([org] * len(y)); pn_fold.extend([fi] * len(y))
pn_H = np.vstack(pn_H); pn_y = np.concatenate(pn_y)
pn_org = np.array(pn_org); pn_fold = np.array(pn_fold)

pan_splits = [(np.flatnonzero(pn_fold != i), np.flatnonzero(pn_fold == i)) for i in range(3)]
results["pannuke_pan"] = eval_floors(pn_H, pn_y, pan_splits, list(range(5)))
print("  Pan-cancer (5-cls) :", fmt(results["pannuke_pan"]))

mb = pn_org == "Breast"
br_splits = [(np.flatnonzero(pn_fold[mb] != i), np.flatnonzero(pn_fold[mb] == i)) for i in range(3)]
results["pannuke_breast"] = eval_floors(pn_H[mb], pn_y[mb], br_splits, list(range(5)))
print("  Breast-only (5-cls):", fmt(results["pannuke_breast"]))

# --- 2. NuCLS (5-fold slide-grouped CV) ---
print("\n=== 2. NuCLS MEASURED FLOORS (5-fold StratifiedGroupKFold on slide_id) ===")
nu_H, nu_y, nu_grp = [], [], []
for fp in sorted(glob.glob("./embs/nucls/**/*.npz", recursive=True)):
    name = os.path.splitext(os.path.basename(fp))[0]
    z = np.load(fp)
    nu_H.append(z["embedding"][:, :5].astype(np.float32))
    nu_y.append(z["labels"].astype(np.int64))
    nu_grp.extend([name.split("_id-")[0]] * len(z["labels"]))
nu_H = np.vstack(nu_H); nu_y = np.concatenate(nu_y); nu_grp = np.array(nu_grp)
nu_splits = list(StratifiedGroupKFold(n_splits=5).split(nu_H, nu_y, nu_grp))
results["nucls"] = eval_floors(nu_H, nu_y, nu_splits, list(range(7)))
print("  NuCLS (7-cls)      :", fmt(results["nucls"]))

# --- 3. BRACS WSI Train/Test Overlap Audit + Measured Floors ---
print("\n=== 3. BRACS WSI TRAIN/TEST OVERLAP AUDIT & MEASURED FLOORS ===")
df = pd.read_csv("./data/graph-bracs/metadata.csv").reset_index(drop=True)
df["wsi_id"] = df["sample_id"].apply(lambda s: "_".join(s.split("_")[:2]))
tr_wsis = set(df.loc[df["split"] == "train", "wsi_id"])
te_wsis = set(df.loc[df["split"] == "test", "wsi_id"])
overlap = tr_wsis & te_wsis
te_rois_in_overlap = int(df.loc[(df["split"] == "test") & (df["wsi_id"].isin(overlap))].shape[0])
print(f"  Train WSIs: {len(tr_wsis)} | Test WSIs: {len(te_wsis)} | Shared WSIs: {len(overlap)} | Test ROIs from shared WSIs: {te_rois_in_overlap}/{int((df['split']=='test').sum())}")

H_br = np.stack([np.load(f"./embs/bracs/{sid}.npy")[:9].astype(np.float32) for sid in df["sample_id"]])
y_br = LabelEncoder().fit_transform(df["label"].values)
tr_m = (df["split"] == "train").values
te_m = (df["split"] == "test").values

skf_br = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(H_br[tr_m], y_br[tr_m]))
sgkf_br = list(StratifiedGroupKFold(n_splits=5).split(H_br[tr_m], y_br[tr_m], df.loc[tr_m, "wsi_id"].values))
test_split_br = [(np.flatnonzero(tr_m), np.flatnonzero(te_m))]

results["bracs_skf"] = eval_floors(H_br[tr_m], y_br[tr_m], skf_br, list(range(7)))
results["bracs_wsi"] = eval_floors(H_br[tr_m], y_br[tr_m], sgkf_br, list(range(7)))
results["bracs_test"] = eval_floors(H_br, y_br, test_split_br, list(range(7)))
print("  BRACS 5-Fold CV    :", fmt(results["bracs_skf"]))
print("  BRACS WSI-Grp CV   :", fmt(results["bracs_wsi"]))
print("  BRACS Official Test:", fmt(results["bracs_test"]))

results["bracs_wsi_overlap"] = {
    "train_wsis": len(tr_wsis), "test_wsis": len(te_wsis),
    "shared_wsis": len(overlap), "test_rois_from_shared_wsis": te_rois_in_overlap,
}
os.makedirs("./results", exist_ok=True)
with open("./results/measured_floors_and_bracs_wsi.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved ./results/measured_floors_and_bracs_wsi.json")
