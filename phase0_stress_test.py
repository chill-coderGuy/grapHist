import glob, os, time, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, r2_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PT_ROOT = "./data/graph-pannuke/data"
EMB_ROOT = "./embs/pannuke"
FOLDS = ["fold_1", "fold_2", "fold_3"]
SEED = 0

def set_seed(s=0):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

def load_fold(fold):
    rng = np.random.default_rng(SEED)
    pt_files = sorted(glob.glob(os.path.join(PT_ROOT, fold, "*.pt")))
    X_list, H_list, deg_list = [], [], []
    pos_pairs, rand_neg_pairs, hop2_neg_pairs = [], [], []
    offset = 0

    for fp in pt_files:
        name = os.path.splitext(os.path.basename(fp))[0]
        g = torch.load(fp, weights_only=False)
        h = np.load(os.path.join(EMB_ROOT, fold, f"{name}.npz"))["embedding"].astype(np.float32)
        x = g.x.numpy().astype(np.float32)
        n = x.shape[0]
        ei = g.edge_index.numpy()

        A = np.zeros((n, n), dtype=np.int32)
        if ei.shape[1] > 0:
            mask = ei[0] != ei[1]
            A[ei[0][mask], ei[1][mask]] = 1
            A = ((A + A.T) > 0).astype(np.int32)

        deg = A.sum(axis=1).astype(np.float32)
        A2 = A @ A
        iu, iv = np.triu_indices(n, k=1)
        is_edge = A[iu, iv] == 1
        p_u, p_v = iu[is_edge], iv[is_edge]
        m = len(p_u)

        if m > 0:
            pos_pairs.append(np.stack([p_u + offset, p_v + offset], axis=1))
            non_edge = ~is_edge
            nu, nv = iu[non_edge], iv[non_edge]
            if len(nu) > 0:
                k = min(m, len(nu))
                idx = rng.choice(len(nu), size=k, replace=False)
                rand_neg_pairs.append(np.stack([nu[idx] + offset, nv[idx] + offset], axis=1))

            is_2hop = non_edge & (A2[iu, iv] > 0)
            h2u, h2v = iu[is_2hop], iv[is_2hop]
            if len(h2u) > 0:
                k2 = min(m, len(h2u))
                idx2 = rng.choice(len(h2u), size=k2, replace=False)
                hop2_neg_pairs.append(np.stack([h2u[idx2] + offset, h2v[idx2] + offset], axis=1))

        X_list.append(x)
        H_list.append(h)
        deg_list.append(deg)
        offset += n

    return {
        "X": np.vstack(X_list),
        "H": np.vstack(H_list),
        "deg": np.concatenate(deg_list),
        "pos": np.vstack(pos_pairs).astype(np.int64),
        "rand_neg": np.vstack(rand_neg_pairs).astype(np.int64),
        "hop2_neg": np.vstack(hop2_neg_pairs).astype(np.int64),
    }

class StrongMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, out_dim),
        )
    def forward(self, x):
        return self.net(x)

def cosine_baseline_auc(Z, pos, neg):
    Z_t = F.normalize(torch.from_numpy(Z).to(DEVICE), dim=1, eps=1e-8)
    pairs = torch.from_numpy(np.vstack([pos, neg])).to(DEVICE)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), 16384):
            p = pairs[i:i+16384]
            scores.append((Z_t[p[:, 0]] * Z_t[p[:, 1]]).sum(dim=1).cpu().numpy())
    del Z_t, pairs
    torch.cuda.empty_cache()
    return float(roc_auc_score(y, np.concatenate(scores)))

def stress_degree_probe(name, Z_tr, deg_tr, Z_te, deg_te, epochs=50, bs=1024, lr=1e-3):
    set_seed(SEED)
    Z_tr_t = torch.from_numpy(Z_tr).to(DEVICE)
    y_tr_t = torch.from_numpy(deg_tr.reshape(-1, 1).astype(np.float32)).to(DEVICE)
    Z_te_t = torch.from_numpy(Z_te).to(DEVICE)

    model = StrongMLP(Z_tr.shape[1], 1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    n = Z_tr_t.size(0)
    best_te = -1e9

    print(f"\n--- Degree Probe [{name}] (dim={Z_tr.shape[1]}) ---")
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss_fn(model(Z_tr_t[idx]), y_tr_t[idx]).backward()
            opt.step()
        sched.step()

        if ep in (5, 15, 30, 50):
            model.eval()
            with torch.no_grad():
                p_tr = torch.cat([model(Z_tr_t[i:i+4096]) for i in range(0, n, 4096)]).cpu().numpy().ravel()
                p_te = torch.cat([model(Z_te_t[i:i+4096]) for i in range(0, len(Z_te_t), 4096)]).cpu().numpy().ravel()
            r2_tr = r2_score(deg_tr, p_tr)
            r2_te = r2_score(deg_te, p_te)
            best_te = max(best_te, r2_te)
            print(f"  ep {ep:2d} | train R2 = {r2_tr:.4f} | test R2 = {r2_te:.4f}")

    del Z_tr_t, y_tr_t, Z_te_t, model
    torch.cuda.empty_cache()
    return best_te

def concat_pairs(Z_list, pos_list, neg_list):
    Z_all = np.vstack(Z_list)
    pairs_all, y_all = [], []
    off = 0
    for Z, p, ng in zip(Z_list, pos_list, neg_list):
        pairs_all.append(p + off)
        pairs_all.append(ng + off)
        y_all.append(np.ones(len(p), dtype=np.float32))
        y_all.append(np.zeros(len(ng), dtype=np.float32))
        off += len(Z)
    return Z_all, np.vstack(pairs_all), np.concatenate(y_all)

def stress_edge_probe(name, Z_tr_list, pos_tr_list, neg_tr_list, Z_te, pos_te, neg_te, epochs=40, bs=2048, lr=1e-3):
    set_seed(SEED)
    Z_tr_np, pairs_tr_np, y_tr_np = concat_pairs(Z_tr_list, pos_tr_list, neg_tr_list)
    Z_tr_t = torch.from_numpy(Z_tr_np).to(DEVICE)
    Z_tr_n = F.normalize(Z_tr_t, dim=1, eps=1e-8)
    pairs_tr_t = torch.from_numpy(pairs_tr_np).to(DEVICE)
    y_tr_t = torch.from_numpy(y_tr_np).to(DEVICE).unsqueeze(1)

    Z_te_t = torch.from_numpy(Z_te).to(DEVICE)
    Z_te_n = F.normalize(Z_te_t, dim=1, eps=1e-8)
    pairs_te_t = torch.from_numpy(np.vstack([pos_te, neg_te])).to(DEVICE)
    y_te_np = np.concatenate([np.ones(len(pos_te)), np.zeros(len(neg_te))])

    # Fixed 80k train subset for fast train-AUC logging
    rng = np.random.default_rng(SEED)
    sub_idx = rng.choice(len(pairs_tr_np), size=min(80000, len(pairs_tr_np)), replace=False)
    sub_pairs_t = pairs_tr_t[sub_idx]
    sub_y_np = y_tr_np[sub_idx]

    in_dim = Z_tr_t.size(1) * 2 + 1
    model = StrongMLP(in_dim, 1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    m = pairs_tr_t.size(0)
    best_te = 0.0

    def make_pf(Zt, Zn, p):
        hu, hv = Zt[p[:, 0]], Zt[p[:, 1]]
        cos = (Zn[p[:, 0]] * Zn[p[:, 1]]).sum(dim=1, keepdim=True)
        return torch.cat([hu * hv, torch.abs(hu - hv), cos], dim=1)

    def eval_auc(Zt, Zn, pairs_t, y_np):
        model.eval()
        logits = []
        with torch.no_grad():
            for i in range(0, len(pairs_t), 4096):
                logits.append(model(make_pf(Zt, Zn, pairs_t[i:i+4096])).cpu().numpy().ravel())
        return float(roc_auc_score(y_np, np.concatenate(logits)))

    print(f"\n--- Edge Probe [{name}] (pair_dim={in_dim}, train_pairs={m:,}) ---")
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(m, device=DEVICE)
        for i in range(0, m, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss_fn(model(make_pf(Z_tr_t, Z_tr_n, pairs_tr_t[idx])), y_tr_t[idx]).backward()
            opt.step()
        sched.step()

        if ep in (5, 10, 20, 30, 40):
            auc_tr = eval_auc(Z_tr_t, Z_tr_n, sub_pairs_t, sub_y_np)
            auc_te = eval_auc(Z_te_t, Z_te_n, pairs_te_t, y_te_np)
            best_te = max(best_te, auc_te)
            print(f"  ep {ep:2d} | train AUC = {auc_tr:.4f} | test AUC = {auc_te:.4f}")

    del Z_tr_t, Z_tr_n, pairs_tr_t, y_tr_t, Z_te_t, Z_te_n, pairs_te_t, sub_pairs_t, model
    torch.cuda.empty_cache()
    return best_te

t0 = time.time()
print("Loading folds...")
data = [load_fold(f) for f in FOLDS]
print(f"Shapes -> H: {data[0]['H'].shape} | X: {data[0]['X'].shape}")

# Fold 1 as test, Folds 2+3 as train (same split as Phase 0 Fold 1)
tr_idx, te_idx = [1, 2], 0

# Standardize H and X using train folds only
H_tr_raw = np.vstack([data[j]["H"] for j in tr_idx])
h_mu, h_sd = H_tr_raw.mean(0), H_tr_raw.std(0) + 1e-6
H_tr_list = [(data[j]["H"] - h_mu) / h_sd for j in tr_idx]
H_tr = np.vstack(H_tr_list)
H_te = (data[te_idx]["H"] - h_mu) / h_sd

X_tr_raw = np.vstack([data[j]["X"] for j in tr_idx])
x_mu, x_sd = X_tr_raw.mean(0), X_tr_raw.std(0)
valid = x_sd > 1e-6
X_tr_list = [(data[j]["X"][:, valid] - x_mu[valid]) / x_sd[valid] for j in tr_idx]
X_tr = np.vstack(X_tr_list)
X_te = (data[te_idx]["X"][:, valid] - x_mu[valid]) / x_sd[valid]

deg_tr = np.concatenate([data[j]["deg"] for j in tr_idx])
deg_te = data[te_idx]["deg"]

print("\n=== 1. ZERO-PARAMETER COSINE SIMILARITY BASELINE (Fold 1 test) ===")
print(f"Raw H cos(u,v)  | rand AUC = {cosine_baseline_auc(data[te_idx]['H'], data[te_idx]['pos'], data[te_idx]['rand_neg']):.4f} | 2-hop AUC = {cosine_baseline_auc(data[te_idx]['H'], data[te_idx]['pos'], data[te_idx]['hop2_neg']):.4f}")
print(f"Std H cos(u,v)  | rand AUC = {cosine_baseline_auc(H_te, data[te_idx]['pos'], data[te_idx]['rand_neg']):.4f} | 2-hop AUC = {cosine_baseline_auc(H_te, data[te_idx]['pos'], data[te_idx]['hop2_neg']):.4f}")
print(f"Std X cos(u,v)  | rand AUC = {cosine_baseline_auc(X_te, data[te_idx]['pos'], data[te_idx]['rand_neg']):.4f} | 2-hop AUC = {cosine_baseline_auc(X_te, data[te_idx]['pos'], data[te_idx]['hop2_neg']):.4f}")

print("\n=== 2. DEGREE PROBE STRESS TEST (H vs Raw X Control) ===")
best_deg_H = stress_degree_probe("Frozen H (graphist.pt)", H_tr, deg_tr, H_te, deg_te)
best_deg_X = stress_degree_probe("Raw X (no graph edges)", X_tr, deg_tr, X_te, deg_te)

print("\n=== 3. EDGE PROBE STRESS TEST (H vs Raw X Control) ===")
best_e_rand_H = stress_edge_probe("Frozen H | random negs", H_tr_list, [data[j]["pos"] for j in tr_idx], [data[j]["rand_neg"] for j in tr_idx], H_te, data[te_idx]["pos"], data[te_idx]["rand_neg"])
best_e_2hop_H = stress_edge_probe("Frozen H | 2-hop negs ", H_tr_list, [data[j]["pos"] for j in tr_idx], [data[j]["hop2_neg"] for j in tr_idx], H_te, data[te_idx]["pos"], data[te_idx]["hop2_neg"])
best_e_rand_X = stress_edge_probe("Raw X    | random negs", X_tr_list, [data[j]["pos"] for j in tr_idx], [data[j]["rand_neg"] for j in tr_idx], X_te, data[te_idx]["pos"], data[te_idx]["rand_neg"])
best_e_2hop_X = stress_edge_probe("Raw X    | 2-hop negs ", X_tr_list, [data[j]["pos"] for j in tr_idx], [data[j]["hop2_neg"] for j in tr_idx], X_te, data[te_idx]["pos"], data[te_idx]["hop2_neg"])

print(f"\n=== STRESS-TEST VERDICT (elapsed {time.time()-t0:.1f}s) ===")
print(f"Degree R2 (best test)      : Frozen H = {best_deg_H:.4f} | Raw X = {best_deg_X:.4f} | GNN gain = {best_deg_H - best_deg_X:+.4f}")
print(f"Edge AUC rand (best test)  : Frozen H = {best_e_rand_H:.4f} | Raw X = {best_e_rand_X:.4f} | GNN gain = {best_e_rand_H - best_e_rand_X:+.4f}")
print(f"Edge AUC 2-hop (best test) : Frozen H = {best_e_2hop_H:.4f} | Raw X = {best_e_2hop_X:.4f} | GNN gain = {best_e_2hop_H - best_e_2hop_X:+.4f}")
