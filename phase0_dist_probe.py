import glob, json, os, sys, time, torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import r2_score

sys.path.insert(0, "./src/train")
from models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PT_ROOT = "./data/graph-pannuke/data"
EMB_ROOT = "./embs/pannuke"
FOLDS = ["fold_1", "fold_2", "fold_3"]
SEED = 0

# 1. Exact unique parameter count via build_model (closes Error #5)
class Args:
    encoder="acm_gin"; decoder="acm_gin"; drop_edge_rate=0.0; mask_rate=0.5; replace_rate=0.1
    num_hidden=512; num_layers=5; num_heads=4; num_out_heads=1; residual=None
    attn_drop=0.1; in_drop=0.2; norm=None; negative_slope=0.2; batchnorm=False
    activation="prelu"; loss_fn="sce"; alpha_l=3; concat_hidden=True
    num_features=96; num_edge_features=1

m = build_model(Args())
enc_u = sum(p.numel() for p in m.encoder.parameters())
dec_u = sum(p.numel() for p in m.decoder.parameters())
tot_u = sum(p.numel() for p in m.parameters())
print("=== 1. EXACT UNIQUE PARAMETER COUNT (build_model) ===")
print(f"Encoder: {enc_u:,} ({enc_u/1e6:.2f}M) | Decoder: {dec_u:,} ({dec_u/1e6:.2f}M) | Total PreModel: {tot_u:,} ({tot_u/1e6:.2f}M)\n")
del m

def set_seed(s=0):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def load_fold(fold):
    graphs = []
    for fp in sorted(glob.glob(os.path.join(PT_ROOT, fold, "*.pt"))):
        name = os.path.splitext(os.path.basename(fp))[0]
        g = torch.load(fp, weights_only=False)
        h = np.load(os.path.join(EMB_ROOT, fold, f"{name}.npz"))["embedding"].astype(np.float32)
        x = g.x.numpy().astype(np.float32)
        n = x.shape[0]
        ei = g.edge_index.numpy()
        ea = g.edge_attr.numpy().reshape(-1).astype(np.float32)

        A = np.zeros((n, n), dtype=np.int32)
        D = np.zeros((n, n), dtype=np.float32)
        Dc = np.zeros((n, n), dtype=np.int32)
        for idx in range(ei.shape[1]):
            u, v = int(ei[0, idx]), int(ei[1, idx])
            if u == v: continue
            A[u, v] = 1; A[v, u] = 1
            d = float(ea[idx])
            D[u, v] += d; Dc[u, v] += 1
            D[v, u] += d; Dc[v, u] += 1
        D = np.where(Dc > 0, D / np.maximum(Dc, 1), 0.0)
        deg = A.sum(axis=1)
        mean_d = np.where(deg > 0, D.sum(axis=1) / np.maximum(deg, 1), np.nan).astype(np.float32)

        iu, iv = np.triu_indices(n, k=1)
        is_e = A[iu, iv] == 1
        pos = np.stack([iu[is_e], iv[is_e]], axis=1).astype(np.int64) if is_e.any() else np.empty((0, 2), dtype=np.int64)
        ed = D[iu[is_e], iv[is_e]].astype(np.float32) if is_e.any() else np.empty((0,), dtype=np.float32)
        graphs.append({"X": x, "H": h, "mean_d": mean_d, "pos": pos, "edge_d": ed})
    return graphs

def assemble(graphs):
    X, H, md, pos, ed = [], [], [], [], []
    off = 0
    for g in graphs:
        X.append(g["X"]); H.append(g["H"]); md.append(g["mean_d"])
        if len(g["pos"]): pos.append(g["pos"] + off); ed.append(g["edge_d"])
        off += len(g["mean_d"])
    return {"X": np.vstack(X), "H": np.vstack(H), "mean_d": np.concatenate(md),
            "pos": np.vstack(pos), "edge_d": np.concatenate(ed)}

class MLP2(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1))
    def forward(self, x): return self.net(x)

def train_node_reg(Z_tr, y_tr, Z_va, y_va, Z_te, y_te, max_epochs=40, patience=6, bs=2048):
    set_seed(SEED)
    m_tr, m_va, m_te = ~np.isnan(y_tr), ~np.isnan(y_va), ~np.isnan(y_te)
    Z_tr, y_tr = Z_tr[m_tr], y_tr[m_tr]
    Z_va, y_va = Z_va[m_va], y_va[m_va]
    Z_te, y_te = Z_te[m_te], y_te[m_te]
    ymu, ysd = y_tr.mean(), y_tr.std() + 1e-6

    Ztr = torch.from_numpy(Z_tr).to(DEVICE)
    Ytr = torch.from_numpy(((y_tr - ymu) / ysd).reshape(-1, 1).astype(np.float32)).to(DEVICE)
    Zva = torch.from_numpy(Z_va).to(DEVICE)
    Zte = torch.from_numpy(Z_te).to(DEVICE)

    model = MLP2(Z_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_v, best_sd, no_imp = -1e9, None, 0

    def ev(Zt, y_np):
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(Zt[i:i+4096]) for i in range(0, len(Zt), 4096)]).cpu().numpy().ravel()
        return float(r2_score(y_np, p * ysd + ymu))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Ztr), device=DEVICE)
        for i in range(0, len(Ztr), bs):
            idx = perm[i:i+bs]; opt.zero_grad(); loss_fn(model(Ztr[idx]), Ytr[idx]).backward(); opt.step()
        v = ev(Zva, y_va)
        if v > best_v + 1e-4:
            best_v, no_imp = v, 0
            best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience: break
    model.load_state_dict(best_sd)
    return ev(Zte, y_te)

def train_edge_reg(Z_tr, p_tr, y_tr, Z_va, p_va, y_va, Z_te, p_te, y_te, max_epochs=40, patience=6, bs=2048):
    set_seed(SEED)
    ymu, ysd = y_tr.mean(), y_tr.std() + 1e-6
    Ztr, Zva, Zte = torch.from_numpy(Z_tr).to(DEVICE), torch.from_numpy(Z_va).to(DEVICE), torch.from_numpy(Z_te).to(DEVICE)
    ptr, pva, pte = torch.from_numpy(p_tr).to(DEVICE), torch.from_numpy(p_va).to(DEVICE), torch.from_numpy(p_te).to(DEVICE)
    Ytr = torch.from_numpy(((y_tr - ymu) / ysd).reshape(-1, 1).astype(np.float32)).to(DEVICE)

    model = MLP2(Z_tr.shape[1] * 2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_v, best_sd, no_imp = -1e9, None, 0

    def pf(Zt, p):
        hu, hv = Zt[p[:, 0]], Zt[p[:, 1]]
        return torch.cat([hu * hv, torch.abs(hu - hv)], dim=1)

    def ev(Zt, pt, y_np):
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(pf(Zt, pt[i:i+4096])) for i in range(0, len(pt), 4096)]).cpu().numpy().ravel()
        return float(r2_score(y_np, p * ysd + ymu))

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(ptr), device=DEVICE)
        for i in range(0, len(ptr), bs):
            idx = perm[i:i+bs]; opt.zero_grad(); loss_fn(model(pf(Ztr, ptr[idx])), Ytr[idx]).backward(); opt.step()
        v = ev(Zva, pva, y_va)
        if v > best_v + 1e-4:
            best_v, no_imp = v, 0
            best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience: break
    model.load_state_dict(best_sd)
    return ev(Zte, pte, y_te)

t0 = time.time()
fg = [load_fold(f) for f in FOLDS]
res = {k: [] for k in ["md_H", "md_X", "ed_H", "ed_X"]}

for i in range(3):
    outer_tr = [g for j in range(3) if j != i for g in fg[j]]
    perm = np.random.default_rng(SEED + i).permutation(len(outer_tr))
    n_val = max(1, int(0.10 * len(outer_tr)))
    va, tr, te = assemble([outer_tr[k] for k in perm[:n_val]]), assemble([outer_tr[k] for k in perm[n_val:]]), assemble(fg[i])

    h_mu, h_sd = tr["H"].mean(0), tr["H"].std(0) + 1e-6
    H_tr, H_va, H_te = (tr["H"]-h_mu)/h_sd, (va["H"]-h_mu)/h_sd, (te["H"]-h_mu)/h_sd
    x_mu, x_sd = tr["X"].mean(0), tr["X"].std(0)
    ok = x_sd > 1e-6
    X_tr, X_va, X_te = (tr["X"][:,ok]-x_mu[ok])/x_sd[ok], (va["X"][:,ok]-x_mu[ok])/x_sd[ok], (te["X"][:,ok]-x_mu[ok])/x_sd[ok]

    res["md_H"].append(train_node_reg(H_tr, tr["mean_d"], H_va, va["mean_d"], H_te, te["mean_d"]))
    res["md_X"].append(train_node_reg(X_tr, tr["mean_d"], X_va, va["mean_d"], X_te, te["mean_d"]))
    res["ed_H"].append(train_edge_reg(H_tr, tr["pos"], tr["edge_d"], H_va, va["pos"], va["edge_d"], H_te, te["pos"], te["edge_d"]))
    res["ed_X"].append(train_edge_reg(X_tr, tr["pos"], tr["edge_d"], X_va, va["pos"], va["edge_d"], X_te, te["pos"], te["edge_d"]))
    print(f"Fold {i+1} | MeanDist R2: H={res['md_H'][-1]:.4f} vs X={res['md_X'][-1]:.4f} | EdgeDist R2: H={res['ed_H'][-1]:.4f} vs X={res['ed_X'][-1]:.4f}")

def ms(a): a = np.array(a); return f"{a.mean():.4f} ± {a.std():.4f}"
def dms(a, b): d = np.array(a) - np.array(b); return f"{d.mean():+.4f} ± {d.std():.4f}"

print(f"\n=== 2. PHYSICAL DISTANCE PROBE (val-selected 3-fold, {time.time()-t0:.1f}s) ===")
print(f"Node Mean-Dist R2 : H={ms(res['md_H'])} | X={ms(res['md_X'])} | Delta(H-X)={dms(res['md_H'], res['md_X'])}")
print(f"Edge Distance R2  : H={ms(res['ed_H'])} | X={ms(res['ed_X'])} | Delta(H-X)={dms(res['ed_H'], res['ed_X'])}")
