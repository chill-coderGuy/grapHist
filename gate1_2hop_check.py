import glob, json, sys, time, torch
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

def sample_edges(batch, edge_mask_rate=0.0):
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
    return use_ei, use_ea, ~is_vn, (pu, pv, nk // num_nodes, nk % num_nodes)

def extract_bundle(model_base, graphs):
    model_base.eval()
    loader = DataLoader(graphs, batch_size=256, shuffle=False)
    Xs, Hs, mds, pos_l, rand_l, hop2_l = [], [], [], [], [], []
    off = 0
    rng = np.random.default_rng(SEED)
    with torch.no_grad():
        for b in loader:
            b = b.to(DEVICE)
            rep = model_base.embed(b.x, b.edge_index, b.edge_attr, b.batch).cpu().numpy()
            x_np = b.x.cpu().numpy()
            ptr = b.ptr.cpu().numpy()
            ei = b.edge_index.cpu().numpy()
            ea = b.edge_attr.cpu().numpy().reshape(-1)
            for gi in range(len(ptr) - 1):
                s, e = int(ptr[gi]), int(ptr[gi + 1]) - 1
                n = e - s
                Xs.append(x_np[s:e]); Hs.append(rep[s:e])
                m_e = (ei[0] >= s) & (ei[0] < e) & (ei[1] >= s) & (ei[1] < e) & (ei[0] != ei[1])
                u, v, d = ei[0][m_e] - s, ei[1][m_e] - s, ea[m_e]
                A = np.zeros((n, n), dtype=np.int32)
                D = np.zeros((n, n), dtype=np.float32)
                Dc = np.zeros((n, n), dtype=np.int32)
                for uu, vv, dd in zip(u, v, d):
                    A[uu, vv] = 1; A[vv, uu] = 1
                    D[uu, vv] += dd; Dc[uu, vv] += 1; D[vv, uu] += dd; Dc[vv, uu] += 1
                D = np.where(Dc > 0, D / np.maximum(Dc, 1), 0.0)
                deg = A.sum(1)
                mds.append(np.where(deg > 0, D.sum(1) / np.maximum(deg, 1), np.nan).astype(np.float32))
                A2 = A @ A
                iu, iv = np.triu_indices(n, k=1)
                is_e = A[iu, iv] == 1
                is_2h = (~is_e) & (A2[iu, iv] > 0)
                pu, pv = iu[is_e], iv[is_e]
                ru, rv = iu[~is_e], iv[~is_e]
                hu, hv = iu[is_2h], iv[is_2h]
                if len(pu) and len(ru):
                    k = min(len(pu), len(ru))
                    idx = rng.choice(len(ru), size=k, replace=False)
                    pos_l.append(np.stack([pu, pv], axis=1) + off)
                    rand_l.append(np.stack([ru[idx], rv[idx]], axis=1) + off)
                if len(pu) and len(hu):
                    k2 = min(len(pu), len(hu))
                    idx2 = rng.choice(len(hu), size=k2, replace=False)
                    hop2_l.append(np.stack([hu[idx2], hv[idx2]], axis=1) + off)
                off += n
    return np.vstack(Xs), np.vstack(Hs), np.concatenate(mds), np.vstack(pos_l), np.vstack(rand_l), np.vstack(hop2_l)

def eval_all(model_base, pr_tr_g, pr_te_g):
    Xtr, Htr, md_tr, p_tr, r_tr, h2_tr = extract_bundle(model_base, pr_tr_g)
    Xte, Hte, md_te, p_te, r_te, h2_te = extract_bundle(model_base, pr_te_g)
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
    Htr_s, Hte_s = (Htr - mu) / sd, (Hte - mu) / sd

    # Cosine Rand & 2-hop AUC
    Hn = Hte_s / (np.linalg.norm(Hte_s, axis=1, keepdims=True) + 1e-8)
    pc = (Hn[p_te[:,0]] * Hn[p_te[:,1]]).sum(1)
    rc = (Hn[r_te[:,0]] * Hn[r_te[:,1]]).sum(1)
    hc = (Hn[h2_te[:,0]] * Hn[h2_te[:,1]]).sum(1)
    cos_r = float(roc_auc_score(np.concatenate([np.ones(len(pc)), np.zeros(len(rc))]), np.concatenate([pc, rc])))
    cos_2 = float(roc_auc_score(np.concatenate([np.ones(len(pc)), np.zeros(len(hc))]), np.concatenate([pc, hc])))

    # Centered Ridge Feat R2 & Mean-Dist R2
    x_ok = Xtr.std(0) > 1e-6
    x_mu = Xtr[:, x_ok].mean(0, keepdims=True)
    A_r = Htr_s.T @ Htr_s + 10.0 * np.eye(512, dtype=np.float32)
    W_r = np.linalg.solve(A_r, Htr_s.T @ (Xtr[:, x_ok] - x_mu))
    feat_r2 = float(r2_score(Xte[:, x_ok], Hte_s @ W_r + x_mu, multioutput="uniform_average"))

    m1, m2 = ~np.isnan(md_tr), ~np.isnan(md_te)
    set_random_seed(SEED)
    Xt_m = torch.from_numpy(Htr_s[m1]).to(DEVICE)
    yt_m = torch.from_numpy(md_tr[m1]).to(DEVICE).unsqueeze(1)
    md_mod = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.AdamW(md_mod.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(15):
        perm = torch.randperm(len(Xt_m), device=DEVICE)
        for i in range(0, len(Xt_m), 1024):
            idx = perm[i:i+1024]; opt.zero_grad(); F.mse_loss(md_mod(Xt_m[idx]), yt_m[idx]).backward(); opt.step()
    with torch.no_grad():
        md_r2 = float(r2_score(md_te[m2], md_mod(torch.from_numpy(Hte_s[m2]).to(DEVICE)).cpu().numpy().ravel()))

    # MLP Edge probes (Rand and 2-hop)
    Xt, Xte_t = torch.from_numpy(Htr_s).to(DEVICE), torch.from_numpy(Hte_s).to(DEVICE)
    def edge_mlp(neg_tr, neg_te):
        set_random_seed(SEED)
        em = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
        opt = torch.optim.AdamW(em.parameters(), lr=1e-3, weight_decay=1e-4)
        ptr_all = torch.from_numpy(np.vstack([p_tr, neg_tr])).to(DEVICE)
        y_all = torch.cat([torch.ones(len(p_tr)), torch.zeros(len(neg_tr))]).to(DEVICE).unsqueeze(1)
        for _ in range(10):
            perm = torch.randperm(len(ptr_all), device=DEVICE)
            for i in range(0, len(ptr_all), 2048):
                p = ptr_all[perm[i:i+2048]]
                pf = torch.cat([Xt[p[:,0]] * Xt[p[:,1]], (Xt[p[:,0]] - Xt[p[:,1]]).abs()], dim=1)
                opt.zero_grad(); F.binary_cross_entropy_with_logits(em(pf), y_all[perm[i:i+2048]]).backward(); opt.step()
        pte_all = torch.from_numpy(np.vstack([p_te, neg_te])).to(DEVICE)
        yte = np.concatenate([np.ones(len(p_te)), np.zeros(len(neg_te))])
        with torch.no_grad():
            out = []
            for i in range(0, len(pte_all), 4096):
                p = pte_all[i:i+4096]
                pf = torch.cat([Xte_t[p[:,0]] * Xte_t[p[:,1]], (Xte_t[p[:,0]] - Xte_t[p[:,1]]).abs()], dim=1)
                out.append(em(pf).cpu().numpy().ravel())
        return float(roc_auc_score(yte, np.concatenate(out)))

    return feat_r2, md_r2, cos_r, cos_2, edge_mlp(r_tr, r_te), edge_mlp(h2_tr, h2_te)

with open(NORM_JSON) as f:
    scale_vals = json.load(f)
tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])
tr_graphs = [tfm(torch.load(fp, weights_only=False)) for fp in sorted(glob.glob("./data/graph-pannuke/data/fold_1/*.pt"))[:2000]]
f2_pts = sorted(glob.glob("./data/graph-pannuke/data/fold_2/*.pt"))[:1500]
pr_tr_g = [tfm(torch.load(fp, weights_only=False)) for fp in f2_pts[:1000]]
pr_te_g = [tfm(torch.load(fp, weights_only=False)) for fp in f2_pts[1000:1500]]

def run_cfg(name, w_edge, emask, epochs=15):
    set_random_seed(SEED)
    base = build_model(Args()).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    base.load_state_dict(ckpt["model_state_dict"], strict=True)
    if epochs > 0:
        scale = nn.Parameter(torch.tensor(2.0, device=DEVICE))
        bias = nn.Parameter(torch.tensor(0.0, device=DEVICE))
        opt = torch.optim.AdamW([{"params": list(base.parameters()), "lr": 3e-4}, {"params": [scale, bias], "lr": 1e-2}], weight_decay=1e-4)
        loader = DataLoader(tr_graphs, batch_size=64, shuffle=True)
        for _ in range(epochs):
            base.train()
            for b in loader:
                b = b.to(DEVICE); opt.zero_grad()
                base(b).backward()
                if w_edge > 0.0:
                    use_ei, use_ea, real_m, (pu, pv, nu, nv) = sample_edges(b, emask)
                    rep = base.embed(b.x, use_ei, use_ea, b.batch)
                    z = F.normalize(rep - rep[real_m].mean(0, keepdim=True), p=2, dim=-1)
                    pc = (z[pu] * z[pv]).sum(-1); nc = (z[nu] * z[nv]).sum(-1)
                    logits = scale * torch.cat([pc, nc]) + bias
                    y = torch.cat([torch.ones_like(pc), torch.zeros_like(nc)])
                    (w_edge * F.binary_cross_entropy_with_logits(logits, y)).backward()
                torch.nn.utils.clip_grad_norm_(list(base.parameters()) + [scale, bias], 2.0)
                opt.step()
    fr, md, cr, c2, mr, m2 = eval_all(base, pr_tr_g, pr_te_g)
    print(f"[{name:24s}] FeatR2={fr:.4f} | MeanDistR2={md:.4f} | RandAUC(Cos/MLP)={cr:.4f}/{mr:.4f} | 2hopAUC(Cos/MLP)={c2:.4f}/{m2:.4f}")
    del base; torch.cuda.empty_cache()

run_cfg("Frozen graphist.pt",    0.0, 0.0, epochs=0)
run_cfg("Arm A: SCE only",       0.0, 0.0, epochs=15)
run_cfg("Light Mask (em=0.10)",  3.0, 0.10, epochs=15)
run_cfg("Observed GAE (em=0.0)", 3.0, 0.0, epochs=15)
