import glob, json, os, time, torch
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

def load_fold_graph_list(fold):
    rng = np.random.default_rng(SEED)
    graphs = []
    for fp in sorted(glob.glob(os.path.join(PT_ROOT, fold, "*.pt"))):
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

        pos = np.empty((0, 2), dtype=np.int64)
        rneg = np.empty((0, 2), dtype=np.int64)
        h2neg = np.empty((0, 2), dtype=np.int64)
        pos_cn = np.empty((0,), dtype=np.int32)
        rneg_cn = np.empty((0,), dtype=np.int32)
        h2neg_cn = np.empty((0,), dtype=np.int32)

        if m > 0:
            pos = np.stack([p_u, p_v], axis=1).astype(np.int64)
            pos_cn = A2[p_u, p_v]

            non_edge = ~is_edge
            nu, nv = iu[non_edge], iv[non_edge]
            if len(nu) > 0:
                k = min(m, len(nu))
                idx = rng.choice(len(nu), size=k, replace=False)
                rneg = np.stack([nu[idx], nv[idx]], axis=1).astype(np.int64)
                rneg_cn = A2[nu[idx], nv[idx]]

            is_2hop = non_edge & (A2[iu, iv] > 0)
            h2u, h2v = iu[is_2hop], iv[is_2hop]
            if len(h2u) > 0:
                k2 = min(m, len(h2u))
                idx2 = rng.choice(len(h2u), size=k2, replace=False)
                h2neg = np.stack([h2u[idx2], h2v[idx2]], axis=1).astype(np.int64)
                h2neg_cn = A2[h2u[idx2], h2v[idx2]]

        graphs.append({
            "X": x, "H": h, "deg": deg,
            "pos": pos, "rand_neg": rneg, "hop2_neg": h2neg,
            "pos_cn": pos_cn, "rand_neg_cn": rneg_cn, "hop2_neg_cn": h2neg_cn,
        })
    return graphs

def assemble(graphs):
    X, H, deg = [], [], []
    pos, rneg, h2neg = [], [], []
    pos_cn, rneg_cn, h2neg_cn = [], [], []
    off = 0
    for g in graphs:
        X.append(g["X"]); H.append(g["H"]); deg.append(g["deg"])
        if len(g["pos"]): pos.append(g["pos"] + off); pos_cn.append(g["pos_cn"])
        if len(g["rand_neg"]): rneg.append(g["rand_neg"] + off); rneg_cn.append(g["rand_neg_cn"])
        if len(g["hop2_neg"]): h2neg.append(g["hop2_neg"] + off); h2neg_cn.append(g["hop2_neg_cn"])
        off += len(g["deg"])
    return {
        "X": np.vstack(X), "H": np.vstack(H), "deg": np.concatenate(deg),
        "pos": np.vstack(pos), "rand_neg": np.vstack(rneg), "hop2_neg": np.vstack(h2neg),
        "pos_cn": np.concatenate(pos_cn), "rand_neg_cn": np.concatenate(rneg_cn), "hop2_neg_cn": np.concatenate(h2neg_cn),
    }

class MLP2(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        return self.net(x)

def cosine_auc(Z, pos, neg):
    Zt = F.normalize(torch.from_numpy(Z).to(DEVICE), dim=1, eps=1e-8)
    pairs = torch.from_numpy(np.vstack([pos, neg])).to(DEVICE)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), 16384):
            p = pairs[i:i+16384]
            scores.append((Zt[p[:, 0]] * Zt[p[:, 1]]).sum(dim=1).cpu().numpy())
    del Zt, pairs
    return float(roc_auc_score(y, np.concatenate(scores)))

def train_reg_es(Z_tr, Y_tr, Z_va, Y_va, Z_te, Y_te, max_epochs=40, patience=6, bs=2048, lr=1e-3):
    set_seed(SEED)
    out_dim = 1 if Y_tr.ndim == 1 else Y_tr.shape[1]
    Ztr = torch.from_numpy(Z_tr).to(DEVICE)
    Ytr = torch.from_numpy(Y_tr.reshape(-1, out_dim).astype(np.float32)).to(DEVICE)
    Zva = torch.from_numpy(Z_va).to(DEVICE)
    Zte = torch.from_numpy(Z_te).to(DEVICE)

    model = MLP2(Z_tr.shape[1], out_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    n = Ztr.size(0)

    best_val = -1e9
    best_ep = 0
    best_sd = None
    no_imp = 0

    def eval_r2(Zt, Y_np):
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(Zt[i:i+4096]) for i in range(0, len(Zt), 4096)]).cpu().numpy()
        if out_dim == 1:
            return float(r2_score(Y_np, p.ravel()))
        return float(r2_score(Y_np, p, multioutput="uniform_average"))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss_fn(model(Ztr[idx]), Ytr[idx]).backward()
            opt.step()
        val_r2 = eval_r2(Zva, Y_va)
        if val_r2 > best_val + 1e-4:
            best_val = val_r2
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_sd)
    tr_r2 = eval_r2(Ztr, Y_tr)
    te_r2 = eval_r2(Zte, Y_te)
    del Ztr, Ytr, Zva, Zte, model
    return {"train": tr_r2, "val": best_val, "test": te_r2, "best_ep": best_ep}

def train_edge_es(Z_tr, pos_tr, neg_tr, Z_va, pos_va, neg_va, Z_te, pos_te, neg_te, extra_neg_te=None, max_epochs=40, patience=6, bs=2048, lr=1e-3):
    set_seed(SEED)
    Ztr = torch.from_numpy(Z_tr).to(DEVICE)
    Zva = torch.from_numpy(Z_va).to(DEVICE)
    Zte = torch.from_numpy(Z_te).to(DEVICE)

    p_tr_np = np.vstack([pos_tr, neg_tr])
    y_tr_np = np.concatenate([np.ones(len(pos_tr), dtype=np.float32), np.zeros(len(neg_tr), dtype=np.float32)])
    ptr = torch.from_numpy(p_tr_np).to(DEVICE)
    ytr = torch.from_numpy(y_tr_np).to(DEVICE).unsqueeze(1)

    pva = torch.from_numpy(np.vstack([pos_va, neg_va])).to(DEVICE)
    yva_np = np.concatenate([np.ones(len(pos_va)), np.zeros(len(neg_va))])

    pte = torch.from_numpy(np.vstack([pos_te, neg_te])).to(DEVICE)
    yte_np = np.concatenate([np.ones(len(pos_te)), np.zeros(len(neg_te))])

    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(p_tr_np), size=min(60000, len(p_tr_np)), replace=False)
    ptr_sub = ptr[sub]
    ytr_sub_np = y_tr_np[sub]

    model = MLP2(Ztr.size(1) * 2, 1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    m = ptr.size(0)

    def pf(Zt, p):
        hu, hv = Zt[p[:, 0]], Zt[p[:, 1]]
        return torch.cat([hu * hv, torch.abs(hu - hv)], dim=1)

    def eval_auc(Zt, p_t, y_np):
        model.eval()
        logits = []
        with torch.no_grad():
            for i in range(0, len(p_t), 4096):
                logits.append(model(pf(Zt, p_t[i:i+4096])).cpu().numpy().ravel())
        return float(roc_auc_score(y_np, np.concatenate(logits)))

    best_val = -1e9
    best_ep = 0
    best_sd = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(m, device=DEVICE)
        for i in range(0, m, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss_fn(model(pf(Ztr, ptr[idx])), ytr[idx]).backward()
            opt.step()
        val_auc = eval_auc(Zva, pva, yva_np)
        if val_auc > best_val + 1e-4:
            best_val = val_auc
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_sd)
    tr_auc = eval_auc(Ztr, ptr_sub, ytr_sub_np)
    te_auc = eval_auc(Zte, pte, yte_np)
    extra_auc = None
    if extra_neg_te is not None:
        p_ex = torch.from_numpy(np.vstack([pos_te, extra_neg_te])).to(DEVICE)
        y_ex = np.concatenate([np.ones(len(pos_te)), np.zeros(len(extra_neg_te))])
        extra_auc = eval_auc(Zte, p_ex, y_ex)
        del p_ex

    del Ztr, Zva, Zte, ptr, ytr, pva, pte, ptr_sub, model
    return {"train": tr_auc, "val": best_val, "test": te_auc, "extra_test": extra_auc, "best_ep": best_ep}

t0 = time.time()
print("Loading per-graph fold data...")
fold_graphs = [load_fold_graph_list(f) for f in FOLDS]

metrics = {k: [] for k in [
    "feat_r2_H",
    "deg_r2_H", "deg_r2_X",
    "edge_rand_H", "edge_rand_X",
    "edge_2hop_H", "edge_2hop_X",
    "edge_rand2hop_H", "edge_rand2hop_X",
    "cos_rawH_rand", "cos_rawH_2hop", "cos_stdH_rand", "cos_stdH_2hop", "cos_stdX_rand", "cos_stdX_2hop",
    "cn_rand", "cn_2hop",
]}
fold_details = []

for i in range(3):
    outer_tr_graphs = []
    for j in range(3):
        if j != i:
            outer_tr_graphs.extend(fold_graphs[j])
    rng = np.random.default_rng(SEED + i)
    perm = rng.permutation(len(outer_tr_graphs))
    n_val = max(1, int(0.10 * len(outer_tr_graphs)))
    val_graphs = [outer_tr_graphs[idx] for idx in perm[:n_val]]
    in_tr_graphs = [outer_tr_graphs[idx] for idx in perm[n_val:]]

    tr = assemble(in_tr_graphs)
    va = assemble(val_graphs)
    te = assemble(fold_graphs[i])

    # Fit standardizers STRICTLY on 90% inner-train
    h_mu, h_sd = tr["H"].mean(0), tr["H"].std(0) + 1e-6
    H_tr = (tr["H"] - h_mu) / h_sd
    H_va = (va["H"] - h_mu) / h_sd
    H_te = (te["H"] - h_mu) / h_sd

    x_mu, x_sd = tr["X"].mean(0), tr["X"].std(0)
    valid = x_sd > 1e-6
    X_tr = (tr["X"][:, valid] - x_mu[valid]) / x_sd[valid]
    X_va = (va["X"][:, valid] - x_mu[valid]) / x_sd[valid]
    X_te = (te["X"][:, valid] - x_mu[valid]) / x_sd[valid]

    # Zero-param baselines (evaluated directly on outer test fold)
    cn_r = float(roc_auc_score(np.concatenate([np.ones(len(te["pos_cn"])), np.zeros(len(te["rand_neg_cn"]))]),
                               np.concatenate([te["pos_cn"], te["rand_neg_cn"]])))
    cn_2 = float(roc_auc_score(np.concatenate([np.ones(len(te["pos_cn"])), np.zeros(len(te["hop2_neg_cn"]))]),
                               np.concatenate([te["pos_cn"], te["hop2_neg_cn"]])))
    c_rH_r = cosine_auc(te["H"], te["pos"], te["rand_neg"])
    c_rH_2 = cosine_auc(te["H"], te["pos"], te["hop2_neg"])
    c_sH_r = cosine_auc(H_te, te["pos"], te["rand_neg"])
    c_sH_2 = cosine_auc(H_te, te["pos"], te["hop2_neg"])
    c_sX_r = cosine_auc(X_te, te["pos"], te["rand_neg"])
    c_sX_2 = cosine_auc(X_te, te["pos"], te["hop2_neg"])

    # Validation-selected MLP probes (identical protocol for H and X)
    r_feat = train_reg_es(H_tr, X_tr, H_va, X_va, H_te, X_te)
    r_deg_H = train_reg_es(H_tr, tr["deg"], H_va, va["deg"], H_te, te["deg"])
    r_deg_X = train_reg_es(X_tr, tr["deg"], X_va, va["deg"], X_te, te["deg"])

    r_er_H = train_edge_es(H_tr, tr["pos"], tr["rand_neg"], H_va, va["pos"], va["rand_neg"], H_te, te["pos"], te["rand_neg"], extra_neg_te=te["hop2_neg"])
    r_er_X = train_edge_es(X_tr, tr["pos"], tr["rand_neg"], X_va, va["pos"], va["rand_neg"], X_te, te["pos"], te["rand_neg"], extra_neg_te=te["hop2_neg"])
    r_e2_H = train_edge_es(H_tr, tr["pos"], tr["hop2_neg"], H_va, va["pos"], va["hop2_neg"], H_te, te["pos"], te["hop2_neg"])
    r_e2_X = train_edge_es(X_tr, tr["pos"], tr["hop2_neg"], X_va, va["pos"], va["hop2_neg"], X_te, te["pos"], te["hop2_neg"])

    metrics["feat_r2_H"].append(r_feat["test"])
    metrics["deg_r2_H"].append(r_deg_H["test"]); metrics["deg_r2_X"].append(r_deg_X["test"])
    metrics["edge_rand_H"].append(r_er_H["test"]); metrics["edge_rand_X"].append(r_er_X["test"])
    metrics["edge_rand2hop_H"].append(r_er_H["extra_test"]); metrics["edge_rand2hop_X"].append(r_er_X["extra_test"])
    metrics["edge_2hop_H"].append(r_e2_H["test"]); metrics["edge_2hop_X"].append(r_e2_X["test"])
    metrics["cos_rawH_rand"].append(c_rH_r); metrics["cos_rawH_2hop"].append(c_rH_2)
    metrics["cos_stdH_rand"].append(c_sH_r); metrics["cos_stdH_2hop"].append(c_sH_2)
    metrics["cos_stdX_rand"].append(c_sX_r); metrics["cos_stdX_2hop"].append(c_sX_2)
    metrics["cn_rand"].append(cn_r); metrics["cn_2hop"].append(cn_2)

    fold_details.append({
        "fold": i + 1, "feat_H": r_feat, "deg_H": r_deg_H, "deg_X": r_deg_X,
        "edge_rand_H": r_er_H, "edge_rand_X": r_er_X, "edge_2hop_H": r_e2_H, "edge_2hop_X": r_e2_X,
    })
    print(
        f"Fold {i+1} | Feat R2={r_feat['test']:.4f}(ep{r_feat['best_ep']}) | "
        f"Deg R2 H={r_deg_H['test']:.4f}(tr={r_deg_H['train']:.2f},ep{r_deg_H['best_ep']}) vs X={r_deg_X['test']:.4f}(ep{r_deg_X['best_ep']}) | "
        f"RandAUC H={r_er_H['test']:.4f}(tr={r_er_H['train']:.2f},ep{r_er_H['best_ep']}) vs X={r_er_X['test']:.4f}(ep{r_er_X['best_ep']}) | "
        f"2hopAUC H={r_e2_H['test']:.4f} vs X={r_e2_X['test']:.4f}"
    )

def ms(arr):
    a = np.array(arr)
    return f"{a.mean():.4f} ± {a.std():.4f}"

def delta_ms(a_key, b_key):
    d = np.array(metrics[a_key]) - np.array(metrics[b_key])
    return f"{d.mean():+.4f} ± {d.std():.4f}"

print(f"\n=== CLEAN VAL-SELECTED PHASE 0 TABLE (3-fold mean ± std, elapsed {time.time()-t0:.1f}s) ===")
print(f"Reference | Feature Recon R2 (H -> X)    : {ms(metrics['feat_r2_H'])}")
print(f"PRIMARY   | Degree Recon R2              : H={ms(metrics['deg_r2_H'])} | X={ms(metrics['deg_r2_X'])} | Delta(H-X)={delta_ms('deg_r2_H', 'deg_r2_X')}")
print(f"PRIMARY   | Edge AUC (random negs)       : H={ms(metrics['edge_rand_H'])} | X={ms(metrics['edge_rand_X'])} | Delta(H-X)={delta_ms('edge_rand_H', 'edge_rand_X')} | CN={ms(metrics['cn_rand'])}")
print(f"SECONDARY | Edge AUC (2-hop hard negs)   : H={ms(metrics['edge_2hop_H'])} | X={ms(metrics['edge_2hop_X'])} | Delta(H-X)={delta_ms('edge_2hop_H', 'edge_2hop_X')} | CN={ms(metrics['cn_2hop'])}")
print(f"SECONDARY | Edge AUC (rand->2hop xfer)   : H={ms(metrics['edge_rand2hop_H'])} | X={ms(metrics['edge_rand2hop_X'])}")
print(f"BASELINE  | Cosine Std (rand / 2-hop)    : H={ms(metrics['cos_stdH_rand'])} / {ms(metrics['cos_stdH_2hop'])} | X={ms(metrics['cos_stdX_rand'])} / {ms(metrics['cos_stdX_2hop'])}")
print(f"BASELINE  | Cosine Raw H (rand / 2-hop)  : H={ms(metrics['cos_rawH_rand'])} / {ms(metrics['cos_rawH_2hop'])}")

os.makedirs("./results", exist_ok=True)
with open("./results/phase0_probe_v2.json", "w") as f:
    json.dump({"summary": {k: [float(np.mean(v)), float(np.std(v))] for k, v in metrics.items()}, "folds": fold_details}, f, indent=2)
print("Saved ./results/phase0_probe_v2.json")
