import glob, json, os, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, r2_score
from torch_geometric.data import Batch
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

def bidir_mask_and_negs(batch, edge_mask_rate=0.3):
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
        masked_keys = uniq_keys[torch.randperm(m_u, device=dev)[:n_m]]
        keep_m = ~(real_m & torch.isin(e_key, masked_keys))
    else:
        masked_keys = uniq_keys
        keep_m = torch.ones(ei.size(1), dtype=torch.bool, device=dev)

    use_ei, use_ea = ei[:, keep_m], ea[keep_m]
    kept_keys = torch.unique(e_key[real_m & keep_m])
    ka, kb = kept_keys // num_nodes, kept_keys % num_nodes
    deg_obs = torch.bincount(torch.cat([ka, kb]), minlength=num_nodes).float()

    pu, pv = masked_keys // num_nodes, masked_keys % num_nodes
    pg = bv[pu]; starts = ptr[pg]; lens = (ptr[pg + 1] - 1) - starts
    rep_s, rep_l = starts.repeat(8), lens.repeat(8)
    ok = rep_l >= 2; rep_s, rep_l = rep_s[ok], rep_l[ok]
    ru = rep_s + torch.minimum((torch.rand(len(rep_s), device=dev) * rep_l).long(), rep_l - 1)
    rv = rep_s + torch.minimum((torch.rand(len(rep_s), device=dev) * rep_l).long(), rep_l - 1)
    diff = ru != rv; ru, rv = ru[diff], rv[diff]
    nk = torch.minimum(ru, rv) * num_nodes + torch.maximum(ru, rv)
    nk = torch.unique(nk[~torch.isin(nk, uniq_keys)])
    k = min(nk.numel(), masked_keys.numel())
    nk = nk[torch.randperm(nk.numel(), device=dev)[:k]]
    return use_ei, use_ea, deg_obs, ~is_vn, (pu, pv, nk // num_nodes, nk % num_nodes)

class TwoViewGrASP(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.rep_norm = nn.LayerNorm(512)
        self.edge_head = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1))
        self.deg_head = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1))

    def view1_sce(self, batch):
        return self.base(batch)

    def view2_struct(self, batch, w_edge=1.0, w_deg=1.0, edge_mask_rate=0.3):
        use_ei, use_ea, deg_obs, real_m, (pu, pv, nu, nv) = bidir_mask_and_negs(batch, edge_mask_rate)
        rep = self.base.embed(batch.x, use_ei, use_ea, batch.batch)
        z = self.rep_norm(rep)

        l_edge = torch.zeros((), device=rep.device)
        if w_edge > 0.0 and pu.numel() > 0 and nu.numel() > 0:
            hu_p, hv_p = z[pu], z[pv]
            hu_n, hv_n = z[nu], z[nv]
            pl = self.edge_head(torch.cat([hu_p * hv_p, (hu_p - hv_p).abs()], dim=-1)).squeeze(-1)
            nl = self.edge_head(torch.cat([hu_n * hv_n, (hu_n - hv_n).abs()], dim=-1)).squeeze(-1)
            l_edge = F.binary_cross_entropy_with_logits(
                torch.cat([pl, nl]), torch.cat([torch.ones_like(pl), torch.zeros_like(nl)])
            )

        l_deg = torch.zeros((), device=rep.device)
        if w_deg > 0.0:
            dt = deg_obs[real_m]
            mu_d, sd_d = dt.mean().detach(), dt.std().detach().clamp(min=1e-4)
            dp = self.deg_head(z[real_m]).squeeze(-1)
            l_deg = F.mse_loss(dp, (dt - mu_d) / sd_d)

        return w_edge * l_edge + w_deg * l_deg, float(l_edge.item()), float(l_deg.item())

def extract_probe_bundle(model_base, graphs):
    model_base.eval()
    loader = DataLoader(graphs, batch_size=256, shuffle=False)
    Hs, degs, pos_l, neg_l = [], [], [], []
    off = 0
    rng = np.random.default_rng(SEED)
    with torch.no_grad():
        for b in loader:
            b = b.to(DEVICE)
            rep = model_base.embed(b.x, b.edge_index, b.edge_attr, b.batch).cpu().numpy()
            ptr = b.ptr.cpu().numpy()
            ei = b.edge_index.cpu().numpy()
            for gi in range(len(ptr) - 1):
                s, e = int(ptr[gi]), int(ptr[gi + 1]) - 1  # drop VN
                n = e - s
                Hs.append(rep[s:e])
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
    return np.vstack(Hs), np.concatenate(degs), np.vstack(pos_l), np.vstack(neg_l)

def quick_probe_eval(model_base, probe_tr_graphs, probe_te_graphs):
    Htr, dtr, ptr_p, ntr_p = extract_probe_bundle(model_base, probe_tr_graphs)
    Hte, dte, pte_p, nte_p = extract_probe_bundle(model_base, probe_te_graphs)
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
    Htr = (Htr - mu) / sd; Hte = (Hte - mu) / sd

    # Degree MLP probe (15 epochs, standardized)
    set_random_seed(SEED)
    d_mod = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.AdamW(d_mod.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(Htr).to(DEVICE), torch.from_numpy(dtr).to(DEVICE).unsqueeze(1)
    for _ in range(15):
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), 1024):
            idx = perm[i:i+1024]; opt.zero_grad(); F.mse_loss(d_mod(Xt[idx]), yt[idx]).backward(); opt.step()
    with torch.no_grad():
        dp = d_mod(torch.from_numpy(Hte).to(DEVICE)).cpu().numpy().ravel()
    deg_r2 = float(r2_score(dte, dp))

    # Random-neg Edge MLP probe (10 epochs)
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
    Xte_t = torch.from_numpy(Hte).to(DEVICE)
    pairs_te = torch.from_numpy(np.vstack([pte_p, nte_p])).to(DEVICE)
    y_ete = np.concatenate([np.ones(len(pte_p)), np.zeros(len(nte_p))])
    with torch.no_grad():
        logits = []
        for i in range(0, len(pairs_te), 4096):
            p = pairs_te[i:i+4096]
            pf = torch.cat([Xte_t[p[:,0]] * Xte_t[p[:,1]], (Xte_t[p[:,0]] - Xte_t[p[:,1]]).abs()], dim=1)
            logits.append(e_mod(pf).cpu().numpy().ravel())
    edge_auc = float(roc_auc_score(y_ete, np.concatenate(logits)))
    return deg_r2, edge_auc

with open(NORM_JSON) as f:
    scale_vals = json.load(f)
tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])

f1_pts = sorted(glob.glob("./data/graph-pannuke/data/fold_1/*.pt"))[:2000]
f2_pts = sorted(glob.glob("./data/graph-pannuke/data/fold_2/*.pt"))[:1500]
print(f"Loading 2000 train graphs (fold_1) + 1500 unseen probe graphs (fold_2)...")
tr_graphs = [tfm(torch.load(fp, weights_only=False)) for fp in f1_pts]
pr_tr_g = [tfm(torch.load(fp, weights_only=False)) for fp in f2_pts[:1000]]
pr_te_g = [tfm(torch.load(fp, weights_only=False)) for fp in f2_pts[1000:1500]]

def load_fresh():
    set_random_seed(SEED)
    base = build_model(Args()).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    base.load_state_dict(ckpt["model_state_dict"], strict=True)
    return TwoViewGrASP(base).to(DEVICE)

# 0. Frozen baseline
w0 = load_fresh()
d0, e0 = quick_probe_eval(w0.base, pr_tr_g, pr_te_g)
print(f"\n[0] Frozen graphist.pt (unseen fold_2 probe)     | Deg R2 = {d0:+.4f} | Rand Edge AUC = {e0:.4f}")
del w0

def run_arm(name, w_edge, w_deg, epochs=8):
    t0 = time.time()
    w = load_fresh()
    bb = list(w.base.parameters())
    hd = list(w.rep_norm.parameters()) + list(w.edge_head.parameters()) + list(w.deg_head.parameters())
    opt = torch.optim.AdamW([{"params": bb, "lr": 1e-4}, {"params": hd, "lr": 1e-3}], weight_decay=1e-4)
    loader = DataLoader(tr_graphs, batch_size=128, shuffle=True)
    for ep in range(1, epochs + 1):
        w.train()
        sces, edgs, degs = [], [], []
        for b in loader:
            b = b.to(DEVICE)
            opt.zero_grad()
            l_sce = w.view1_sce(b)
            l_sce.backward()
            sces.append(float(l_sce.item()))
            if w_edge > 0.0 or w_deg > 0.0:
                l_st, le, ld = w.view2_struct(b, w_edge=w_edge, w_deg=w_deg, edge_mask_rate=0.3)
                l_st.backward()
                edgs.append(le); degs.append(ld)
            torch.nn.utils.clip_grad_norm_(w.parameters(), 2.0)
            opt.step()
    dr2, eauc = quick_probe_eval(w.base, pr_tr_g, pr_te_g)
    print(f"[{name:24s}] ({time.time()-t0:4.1f}s) | last SCE={np.mean(sces):.4f} EdgeBCE={np.mean(edgs) if edgs else 0:.4f} DegMSE={np.mean(degs) if degs else 0:.4f} | UNSEEN Deg R2 = {dr2:+.4f} | Rand Edge AUC = {eauc:.4f}")
    del w, opt; torch.cuda.empty_cache()

run_arm("Arm A: SCE only", 0.0, 0.0)
run_arm("Arm B: 2-View SCE+E+D", 1.0, 1.0)
run_arm("Arm C: 2-View SCE+Edge", 1.0, 0.0)
