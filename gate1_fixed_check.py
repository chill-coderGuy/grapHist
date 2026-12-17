import glob, json, os, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, r2_score
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected

sys.path.insert(0, "./src/train")
from models import build_model
from utils import NormalizeData, AddVirtualNode, set_random_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = "./checkpoints/graphist.pt"
NORM_JSON = "./data/tcga/normalization.json"
SEED = 0

class Args:
    encoder = "acm_gin"; decoder = "acm_gin"; drop_edge_rate = 0.0
    mask_rate = 0.5; replace_rate = 0.1; num_hidden = 512; num_layers = 5
    num_heads = 4; num_out_heads = 1; num_edge_features = 1; residual = None
    attn_drop = 0.1; in_drop = 0.2; norm = None; negative_slope = 0.2
    batchnorm = False; activation = "prelu"; loss_fn = "sce"; alpha_l = 3
    concat_hidden = True; num_features = 96

def sample_edges_and_deg(batch, edge_mask_rate=0.0):
    ei, ea, bv, ptr = batch.edge_index, batch.edge_attr, batch.batch, batch.ptr
    num_nodes, dev = batch.x.size(0), ei.device
    vn_idx = ptr[1:] - 1
    is_vn = torch.zeros(num_nodes, dtype=torch.bool, device=dev); is_vn[vn_idx] = True

    u, v = ei[0], ei[1]
    real_m = (~is_vn[u]) & (~is_vn[v]) & (u != v)
    e_key = torch.minimum(u, v).long() * num_nodes + torch.maximum(u, v).long()
    uniq_keys = torch.unique(e_key[real_m])
    m_u = uniq_keys.numel()

    if edge_mask_rate > 0.0 and m_u > 0:
        n_m = max(1, int(edge_mask_rate * m_u))
        target_keys = uniq_keys[torch.randperm(m_u, device=dev)[:n_m]]
        keep_m = ~(real_m & torch.isin(e_key, target_keys))
    else:
        target_keys = uniq_keys
        keep_m = torch.ones(ei.size(1), dtype=torch.bool, device=dev)

    use_ei, use_ea = ei[:, keep_m], ea[keep_m]
    kept_keys = torch.unique(e_key[real_m & keep_m])
    ka, kb = kept_keys // num_nodes, kept_keys % num_nodes
    deg_obs = torch.bincount(torch.cat([ka, kb]), minlength=num_nodes).float()

    pu, pv = target_keys // num_nodes, target_keys % num_nodes
    pg = bv[pu]; starts = ptr[pg]; lens = (ptr[pg + 1] - 1) - starts
    rep_s, rep_l = starts.repeat(8), lens.repeat(8)
    ok = rep_l >= 2; rep_s, rep_l = rep_s[ok], rep_l[ok]
    ru = rep_s + torch.minimum((torch.rand(len(rep_s), device=dev) * rep_l).long(), rep_l - 1)
    rv = rep_s + torch.minimum((torch.rand(len(rep_s), device=dev) * rep_l).long(), rep_l - 1)
    diff = ru != rv; ru, rv = ru[diff], rv[diff]
    nk = torch.minimum(ru, rv) * num_nodes + torch.maximum(ru, rv)
    nk = torch.unique(nk[~torch.isin(nk, uniq_keys)])
    k = min(nk.numel(), target_keys.numel())
    nk = nk[torch.randperm(nk.numel(), device=dev)[:k]]
    return use_ei, use_ea, deg_obs, ~is_vn, (pu, pv, nk // num_nodes, nk % num_nodes)

class FixedCosineGrASP(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.edge_scale = nn.Parameter(torch.tensor(2.0))
        self.edge_bias = nn.Parameter(torch.tensor(0.0))
        self.deg_head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))

    def view2_struct(self, batch, w_edge=3.0, w_deg=1.0, edge_mask_rate=0.0):
        use_ei, use_ea, deg_obs, real_m, (pu, pv, nu, nv) = sample_edges_and_deg(batch, edge_mask_rate)
        rep = self.base.embed(batch.x, use_ei, use_ea, batch.batch)
        # Center across real nodes before L2-norm so cosine starts balanced around 0
        mu_r = rep[real_m].mean(dim=0, keepdim=True)
        z = F.normalize(rep - mu_r, p=2, dim=-1)

        l_edge = torch.zeros((), device=rep.device)
        if w_edge > 0.0 and pu.numel() > 0 and nu.numel() > 0:
            pos_cos = (z[pu] * z[pv]).sum(dim=-1)
            neg_cos = (z[nu] * z[nv]).sum(dim=-1)
            logits = self.edge_scale * torch.cat([pos_cos, neg_cos]) + self.edge_bias
            y = torch.cat([torch.ones_like(pos_cos), torch.zeros_like(neg_cos)])
            l_edge = F.binary_cross_entropy_with_logits(logits, y)

        l_deg = torch.zeros((), device=rep.device)
        if w_deg > 0.0:
            dt = deg_obs[real_m]
            mu_d, sd_d = dt.mean().detach(), dt.std().detach().clamp(min=1e-4)
            dp = self.deg_head(rep[real_m]).squeeze(-1)
            l_deg = F.mse_loss(dp, (dt - mu_d) / sd_d)

        return w_edge * l_edge + w_deg * l_deg, float(l_edge.item()), float(l_deg.item())

def extract_probe_bundle(model_base, graphs):
    model_base.eval()
    loader = DataLoader(graphs, batch_size=256, shuffle=False)
    Xs, Hs, degs, pos_l, neg_l = [], [], [], [], []
    off = 0
    rng = np.random.default_rng(SEED)
    with torch.no_grad():
        for b in loader:
            b = b.to(DEVICE)
            rep = model_base.embed(b.x, b.edge_index, b.edge_attr, b.batch).cpu().numpy()
            x_np = b.x.cpu().numpy()
            ptr = b.ptr.cpu().numpy()
            ei = b.edge_index.cpu().numpy()
            for gi in range(len(ptr) - 1):
                s, e = int(ptr[gi]), int(ptr[gi + 1]) - 1
                n = e - s
                Xs.append(x_np[s:e]); Hs.append(rep[s:e])
                m_e = (ei[0] >= s) & (ei[0] < e) & (ei[1] >= s) & (ei[1] < e) & (ei[0] != ei[1])
                u, v = ei[0][m_e] - s, ei[1][m_e] - s
                A = np.zeros((n, n), dtype=np.int32)
                if len(u): A[u, v] = 1; A[v, u] = 1
                degs.append(A.sum(axis=1).astype(np.float32))
                iu, iv = np.triu_indices(n, k=1)
                is_e = A[iu, iv] == 1
                pu, pv = iu[is_e], iv[is_e]
                nu, nv = iu[~is_e], iv[~is_e]
                if len(pu) and len(nu):
                    k = min(len(pu), len(nu))
                    idx = rng.choice(len(nu), size=k, replace=False)
                    pos_l.append(np.stack([pu, pv], axis=1) + off)
                    neg_l.append(np.stack([nu[idx], nv[idx]], axis=1) + off)
                off += n
    return np.vstack(Xs), np.vstack(Hs), np.concatenate(degs), np.vstack(pos_l), np.vstack(neg_l)

def eval_unseen(model_base, pr_tr_g, pr_te_g):
    Xtr, Htr, dtr, ptr_p, ntr_p = extract_probe_bundle(model_base, pr_tr_g)
    Xte, Hte, dte, pte_p, nte_p = extract_probe_bundle(model_base, pr_te_g)
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
    Htr_s, Hte_s = (Htr - mu) / sd, (Hte - mu) / sd

    # 1. Zero-param Cosine Edge AUC on standardized H
    Hn = Hte_s / (np.linalg.norm(Hte_s, axis=1, keepdims=True) + 1e-8)
    pc = (Hn[pte_p[:,0]] * Hn[pte_p[:,1]]).sum(1)
    nc = (Hn[nte_p[:,0]] * Hn[nte_p[:,1]]).sum(1)
    cos_auc = float(roc_auc_score(np.concatenate([np.ones(len(pc)), np.zeros(len(nc))]), np.concatenate([pc, nc])))

    # 2. Centered Linear Ridge Feature Recon R2
    x_ok = Xtr.std(0) > 1e-6
    x_mu = Xtr[:, x_ok].mean(0, keepdims=True)
    A_r = Htr_s.T @ Htr_s + 10.0 * np.eye(Htr_s.shape[1], dtype=np.float32)
    W_r = np.linalg.solve(A_r, Htr_s.T @ (Xtr[:, x_ok] - x_mu))
    feat_r2 = float(r2_score(Xte[:, x_ok], Hte_s @ W_r + x_mu, multioutput="uniform_average"))

    # 3. Degree MLP probe
    set_random_seed(SEED)
    Xt = torch.from_numpy(Htr_s).to(DEVICE)
    Xte_t = torch.from_numpy(Hte_s).to(DEVICE)
    d_mod = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.AdamW(d_mod.parameters(), lr=1e-3, weight_decay=1e-4)
    yt = torch.from_numpy(dtr).to(DEVICE).unsqueeze(1)
    for _ in range(15):
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), 1024):
            idx = perm[i:i+1024]; opt.zero_grad(); F.mse_loss(d_mod(Xt[idx]), yt[idx]).backward(); opt.step()
    with torch.no_grad():
        deg_r2 = float(r2_score(dte, d_mod(Xte_t).cpu().numpy().ravel()))

    # 4. Random-neg Edge MLP probe
    set_random_seed(SEED)
    e_mod = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.AdamW(e_mod.parameters(), lr=1e-3, weight_decay=1e-4)
    pairs_tr = torch.from_numpy(np.vstack([ptr_p, ntr_p])).to(DEVICE)
    y_etr = torch.cat([torch.ones(len(ptr_p)), torch.zeros(len(ntr_p))]).to(DEVICE).unsqueeze(1)
    for _ in range(10):
        perm = torch.randperm(len(pairs_tr), device=DEVICE)
        for i in range(0, len(pairs_tr), 2048):
            p = pairs_tr[perm[i:i+2048]]
            pf = torch.cat([Xt[p[:,0]] * Xt[p[:,1]], (Xt[p[:,0]] - Xt[p[:,1]]).abs()], dim=1)
            opt.zero_grad(); F.binary_cross_entropy_with_logits(e_mod(pf), y_etr[perm[i:i+2048]]).backward(); opt.step()
    pairs_te = torch.from_numpy(np.vstack([pte_p, nte_p])).to(DEVICE)
    y_ete = np.concatenate([np.ones(len(pte_p)), np.zeros(len(nte_p))])
    with torch.no_grad():
        logits = []
        for i in range(0, len(pairs_te), 4096):
            p = pairs_te[i:i+4096]
            pf = torch.cat([Xte_t[p[:,0]] * Xte_t[p[:,1]], (Xte_t[p[:,0]] - Xte_t[p[:,1]]).abs()], dim=1)
            logits.append(e_mod(pf).cpu().numpy().ravel())
    mlp_auc = float(roc_auc_score(y_ete, np.concatenate(logits)))
    return feat_r2, deg_r2, cos_auc, mlp_auc

with open(NORM_JSON) as f:
    scale_vals = json.load(f)
tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])
tr_graphs = [tfm(torch.load(fp, weights_only=False)) for fp in sorted(glob.glob("./data/graph-pannuke/data/fold_1/*.pt"))[:2000]]
f2_pts = sorted(glob.glob("./data/graph-pannuke/data/fold_2/*.pt"))[:1500]
pr_tr_g = [tfm(torch.load(fp, weights_only=False)) for fp in f2_pts[:1000]]
pr_te_g = [tfm(torch.load(fp, weights_only=False)) for fp in f2_pts[1000:1500]]

def load_fresh():
    set_random_seed(SEED)
    base = build_model(Args()).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    base.load_state_dict(ckpt["model_state_dict"], strict=True)
    return FixedCosineGrASP(base).to(DEVICE)

w0 = load_fresh()
f0, d0, c0, m0 = eval_unseen(w0.base, pr_tr_g, pr_te_g)
print(f"\n[Frozen graphist.pt        ]        | FeatR2={f0:.4f} | DegR2={d0:+.4f} | CosAUC={c0:.4f} | MLPAUC={m0:.4f}")
del w0

def run_exp(label, w_sce, w_edge, w_deg, emask, lr=3e-4, epochs=15):
    t0 = time.time()
    w = load_fresh()
    opt = torch.optim.AdamW([
        {"params": list(w.base.parameters()), "lr": lr},
        {"params": [w.edge_scale, w.edge_bias], "lr": 1e-2},
        {"params": list(w.deg_head.parameters()), "lr": 1e-3},
    ], weight_decay=1e-4)
    loader = DataLoader(tr_graphs, batch_size=64, shuffle=True)
    for _ in range(epochs):
        w.train(); sces, edgs, degs = [], [], []
        for b in loader:
            b = b.to(DEVICE); opt.zero_grad()
            if w_sce > 0.0:
                l_sce = w_sce * w.base(b); l_sce.backward(); sces.append(float(l_sce.item()))
            if w_edge > 0.0 or w_deg > 0.0:
                l_st, le, ld = w.view2_struct(b, w_edge=w_edge, w_deg=w_deg, edge_mask_rate=emask)
                l_st.backward(); edgs.append(le); degs.append(ld)
            torch.nn.utils.clip_grad_norm_(w.parameters(), 2.0); opt.step()
    fr, dr, ca, ma = eval_unseen(w.base, pr_tr_g, pr_te_g)
    print(f"[{label:26s}] ({time.time()-t0:4.1f}s) | trSCE={np.mean(sces) if sces else 0:.3f} trBCE={np.mean(edgs) if edgs else 0:.3f} trDeg={np.mean(degs) if degs else 0:.3f} | FeatR2={fr:.4f} | DegR2={dr:+.4f} | CosAUC={ca:.4f} | MLPAUC={ma:.4f}")
    del w, opt; torch.cuda.empty_cache()

run_exp("Arm A: SCE only",            1.0, 0.0, 0.0, 0.0)
run_exp("Pure Deg ONLY (no SCE/E)",   0.0, 0.0, 1.0, 0.0)
run_exp("Masked Cosine (em=0.3)",     1.0, 3.0, 0.0, 0.3)
run_exp("Observed GAE  (em=0.0)",     1.0, 3.0, 0.0, 0.0)
run_exp("Observed GAE + Deg",         1.0, 3.0, 3.0, 0.0)
