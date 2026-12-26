import glob, json, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, r2_score
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected
from torch_geometric.utils import scatter

sys.path.insert(0, "./src/train")
from models import build_model
from utils import NormalizeData, AddVirtualNode, set_random_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = "./checkpoints/graphist.pt"
NORM_JSON = "./data/tcga/normalization.json"
OUT_JSON = "./results/e3b_sum_gin_probe.json"
SEED = 0


class Args:
    encoder = "acm_gin"; decoder = "acm_gin"; drop_edge_rate = 0.0
    mask_rate = 0.5; replace_rate = 0.1; num_hidden = 512; num_layers = 5
    num_heads = 4; num_out_heads = 1; num_edge_features = 1; residual = None
    attn_drop = 0.1; in_drop = 0.2; norm = None; negative_slope = 0.2
    batchnorm = False; activation = "prelu"; loss_fn = "sce"; alpha_l = 3
    concat_hidden = True; num_features = 96


def patch_acm_aggr(model_base, aggr_mode: str, scale_c: float = 1.0):
    """Monkey-patches ACM_GIN.forward in-memory without editing src/train/models/acm_gin.py."""
    if aggr_mode == "mean":
        return

    def make_forward(mode, c_val, owner):
        def _forward(self, x, edge_index, edge_weight=None, size=None):
            if isinstance(x, torch.Tensor):
                x = (x, x)
            out = self.propagate(edge_index, x=x, edge_weight=edge_weight, size=size)

            if mode == "sum":
                pass
            elif mode == "vn_safe_sum":
                ew = edge_weight.view(-1)
                deg = scatter(ew, edge_index[1], 0, out.size(0), reduce="sum")
                scale = torch.full_like(deg, c_val)
                vn_idx = getattr(owner, "_vn_idx", None)
                if vn_idx is not None:
                    scale[vn_idx] = deg[vn_idx]
                scale_inv = 1.0 / scale
                scale_inv.masked_fill_(~torch.isfinite(scale_inv), 0.0)
                out = scale_inv.view(-1, 1) * out
            else:
                raise ValueError(f"Unknown mode: {mode}")

            x_r = x[1]
            if x_r is not None:
                out_lowpass = (x_r + out) / 2.0
                out_highpass = (x_r - out) / 2.0

            out_lowpass = self.nn_lowpass(out_lowpass)
            out_highpass = self.nn_highpass(out_highpass)
            out_fullpass = self.nn_fullpass(x_r)

            alpha_lowpass = self.sigmoid(self.nn_lowpass_proj(out_lowpass))
            alpha_highpass = self.sigmoid(self.nn_highpass_proj(out_highpass))
            alpha_fullpass = self.sigmoid(self.nn_fullpass_proj(out_fullpass))
            alpha_cat = torch.concat([alpha_lowpass, alpha_highpass, alpha_fullpass], dim=1)
            alpha_cat = self.softmax(self.nn_mix(alpha_cat / self.T))

            out = alpha_cat[:, 0].view(-1, 1) * out_lowpass
            out = out + alpha_cat[:, 1].view(-1, 1) * out_highpass
            out = out + alpha_cat[:, 2].view(-1, 1) * out_fullpass
            return out
        return _forward

    for mod in (model_base.encoder, model_base.decoder):
        for conv in mod.ACM_convs:
            conv.forward = types.MethodType(make_forward(aggr_mode, scale_c, model_base), conv)


def sample_edges_and_deg(batch, edge_mask_rate=0.0):
    ei, ea, bv, ptr = batch.edge_index, batch.edge_attr, batch.batch, batch.ptr
    num_nodes, dev = batch.x.size(0), ei.device
    vn_idx = ptr[1:] - 1
    is_vn = torch.zeros(num_nodes, dtype=torch.bool, device=dev)
    is_vn[vn_idx] = True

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


class ProbeWrapper(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.edge_scale = nn.Parameter(torch.tensor(2.0))
        self.edge_bias = nn.Parameter(torch.tensor(0.0))
        self.deg_head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1))

    def view2_struct(self, batch, w_edge=3.0, w_deg=1.0, edge_mask_rate=0.0):
        use_ei, use_ea, deg_obs, real_m, (pu, pv, nu, nv) = sample_edges_and_deg(batch, edge_mask_rate)
        self.base._vn_idx = batch.ptr[1:] - 1
        rep = self.base.embed(batch.x, use_ei, use_ea, batch.batch)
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


def extract_bundle(model_base, graphs):
    model_base.eval()
    loader = DataLoader(graphs, batch_size=256, shuffle=False)
    Xs, Hs, degs, mds, pos_l, rand_l, hop2_l = [], [], [], [], [], [], []
    off = 0
    rng = np.random.default_rng(SEED)
    with torch.no_grad():
        for b in loader:
            b = b.to(DEVICE)
            model_base._vn_idx = b.ptr[1:] - 1
            rep = model_base.embed(b.x, b.edge_index, b.edge_attr, b.batch).cpu().numpy()
            if not np.isfinite(rep).all():
                return None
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
                deg = A.sum(1).astype(np.float32)
                degs.append(deg)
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
    return (np.vstack(Xs), np.vstack(Hs), np.concatenate(degs), np.concatenate(mds),
            np.vstack(pos_l), np.vstack(rand_l), np.vstack(hop2_l))


def eval_all(model_base, pr_tr_g, pr_te_g):
    b_tr = extract_bundle(model_base, pr_tr_g)
    b_te = extract_bundle(model_base, pr_te_g)
    if b_tr is None or b_te is None:
        return {"status": "non_finite_embeddings"}
    Xtr, Htr, dtr, md_tr, p_tr, r_tr, h2_tr = b_tr
    Xte, Hte, dte, md_te, p_te, r_te, h2_te = b_te
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
    Htr_s, Hte_s = (Htr - mu) / sd, (Hte - mu) / sd

    # 1. Zero-param Cosine Rand & 2-hop AUC
    Hn = Hte_s / (np.linalg.norm(Hte_s, axis=1, keepdims=True) + 1e-8)
    pc = (Hn[p_te[:, 0]] * Hn[p_te[:, 1]]).sum(1)
    rc = (Hn[r_te[:, 0]] * Hn[r_te[:, 1]]).sum(1)
    hc = (Hn[h2_te[:, 0]] * Hn[h2_te[:, 1]]).sum(1)
    cos_r = float(roc_auc_score(np.concatenate([np.ones(len(pc)), np.zeros(len(rc))]), np.concatenate([pc, rc])))
    cos_2 = float(roc_auc_score(np.concatenate([np.ones(len(pc)), np.zeros(len(hc))]), np.concatenate([pc, hc])))

    # 2. Centered Ridge: Feat R2 and Linear Degree R2
    A_r = Htr_s.T @ Htr_s + 10.0 * np.eye(Htr_s.shape[1], dtype=np.float32)
    x_ok = Xtr.std(0) > 1e-6
    x_mu = Xtr[:, x_ok].mean(0, keepdims=True)
    W_x = np.linalg.solve(A_r, Htr_s.T @ (Xtr[:, x_ok] - x_mu))
    feat_r2 = float(r2_score(Xte[:, x_ok], Hte_s @ W_x + x_mu, multioutput="uniform_average"))

    d_mu = dtr.mean()
    W_d = np.linalg.solve(A_r, Htr_s.T @ (dtr - d_mu))
    deg_r2_lin = float(r2_score(dte, Hte_s @ W_d + d_mu))

    # 3. Degree MLP probe (exact Gate #1 architecture)
    set_random_seed(SEED)
    Xt = torch.from_numpy(Htr_s).to(DEVICE)
    Xte_t = torch.from_numpy(Hte_s).to(DEVICE)
    d_mod = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.AdamW(d_mod.parameters(), lr=1e-3, weight_decay=1e-4)
    yt = torch.from_numpy(dtr).to(DEVICE).unsqueeze(1)
    for _ in range(15):
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), 1024):
            idx = perm[i:i + 1024]; opt.zero_grad(); F.mse_loss(d_mod(Xt[idx]), yt[idx]).backward(); opt.step()
    with torch.no_grad():
        deg_r2_mlp = float(r2_score(dte, d_mod(Xte_t).cpu().numpy().ravel()))

    # 4. Mean-Dist MLP probe
    m1, m2 = ~np.isnan(md_tr), ~np.isnan(md_te)
    set_random_seed(SEED)
    Xt_m = torch.from_numpy(Htr_s[m1]).to(DEVICE)
    yt_m = torch.from_numpy(md_tr[m1]).to(DEVICE).unsqueeze(1)
    md_mod = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.AdamW(md_mod.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(15):
        perm = torch.randperm(len(Xt_m), device=DEVICE)
        for i in range(0, len(Xt_m), 1024):
            idx = perm[i:i + 1024]; opt.zero_grad(); F.mse_loss(md_mod(Xt_m[idx]), yt_m[idx]).backward(); opt.step()
    with torch.no_grad():
        md_r2 = float(r2_score(md_te[m2], md_mod(torch.from_numpy(Hte_s[m2]).to(DEVICE)).cpu().numpy().ravel()))

    # 5. Edge MLP probes (Rand & 2-hop)
    def edge_mlp(neg_tr, neg_te):
        set_random_seed(SEED)
        em = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
        opt = torch.optim.AdamW(em.parameters(), lr=1e-3, weight_decay=1e-4)
        ptr_all = torch.from_numpy(np.vstack([p_tr, neg_tr])).to(DEVICE)
        y_all = torch.cat([torch.ones(len(p_tr)), torch.zeros(len(neg_tr))]).to(DEVICE).unsqueeze(1)
        for _ in range(10):
            perm = torch.randperm(len(ptr_all), device=DEVICE)
            for i in range(0, len(ptr_all), 2048):
                p = ptr_all[perm[i:i + 2048]]
                pf = torch.cat([Xt[p[:, 0]] * Xt[p[:, 1]], (Xt[p[:, 0]] - Xt[p[:, 1]]).abs()], dim=1)
                opt.zero_grad(); F.binary_cross_entropy_with_logits(em(pf), y_all[perm[i:i + 2048]]).backward(); opt.step()
        pte_all = torch.from_numpy(np.vstack([p_te, neg_te])).to(DEVICE)
        yte = np.concatenate([np.ones(len(p_te)), np.zeros(len(neg_te))])
        with torch.no_grad():
            out = []
            for i in range(0, len(pte_all), 4096):
                p = pte_all[i:i + 4096]
                pf = torch.cat([Xte_t[p[:, 0]] * Xte_t[p[:, 1]], (Xte_t[p[:, 0]] - Xte_t[p[:, 1]]).abs()], dim=1)
                out.append(em(pf).cpu().numpy().ravel())
        return float(roc_auc_score(yte, np.concatenate(out)))

    return {
        "status": "ok",
        "feat_r2": round(feat_r2, 4),
        "deg_r2_lin": round(deg_r2_lin, 4),
        "deg_r2_mlp": round(deg_r2_mlp, 4),
        "mean_dist_r2": round(md_r2, 4),
        "rand_cos_auc": round(cos_r, 4),
        "rand_mlp_auc": round(edge_mlp(r_tr, r_te), 4),
        "hop2_cos_auc": round(cos_2, 4),
        "hop2_mlp_auc": round(edge_mlp(h2_tr, h2_te), 4),
    }


def main():
    with open(NORM_JSON) as f:
        scale_vals = json.load(f)
    tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])
    tr_graphs = [tfm(torch.load(fp, weights_only=False)) for fp in sorted(glob.glob("./data/graph-pannuke/data/fold_1/*.pt"))[:2000]]
    f2_pts = sorted(glob.glob("./data/graph-pannuke/data/fold_2/*.pt"))[:1500]
    pr_tr_g = [tfm(torch.load(fp, weights_only=False)) for fp in f2_pts[:1000]]
    pr_te_g = [tfm(torch.load(fp, weights_only=False)) for fp in f2_pts[1000:1500]]

    real_wdegs, vn_wdegs = [], []
    for g in tr_graphs:
        wdeg = scatter(g.edge_attr.view(-1), g.edge_index[1], 0, g.x.size(0), reduce="sum")
        real_wdegs.append(wdeg[:-1])
        vn_wdegs.append(wdeg[-1:])
    real_wdegs = torch.cat(real_wdegs)
    vn_wdegs = torch.cat(vn_wdegs)
    scale_c = float(real_wdegs.mean().item())
    print(f"Weighted deg stats (fold_1 2k): real mean={scale_c:.4f} (std={real_wdegs.std():.4f}, min={real_wdegs.min():.2f}, max={real_wdegs.max():.2f}) | "
          f"VN mean={vn_wdegs.mean():.2f} (max={vn_wdegs.max():.2f})\n")

    results = {"scale_c": round(scale_c, 6), "vn_wdeg_mean": round(float(vn_wdegs.mean().item()), 4), "runs": {}}

    def run_exp(label, aggr_mode, warm_start, w_sce, w_edge, w_deg, epochs, lr=3e-4):
        t0 = time.time()
        set_random_seed(SEED)
        base = build_model(Args()).to(DEVICE)
        if warm_start:
            ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
            base.load_state_dict(ckpt["model_state_dict"], strict=True)
        patch_acm_aggr(base, aggr_mode, scale_c=scale_c)
        w = ProbeWrapper(base).to(DEVICE)

        diverged = False
        sces, edgs, degs = [], [], []
        if epochs > 0:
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
                    w.base._vn_idx = b.ptr[1:] - 1
                    if w_sce > 0.0:
                        l_sce = w_sce * w.base(b)
                        if not torch.isfinite(l_sce):
                            diverged = True; break
                        l_sce.backward(); sces.append(float(l_sce.item()))
                    if w_edge > 0.0 or w_deg > 0.0:
                        l_st, le, ld = w.view2_struct(b, w_edge=w_edge, w_deg=w_deg, edge_mask_rate=0.0)
                        if not torch.isfinite(l_st):
                            diverged = True; break
                        l_st.backward(); edgs.append(le); degs.append(ld)
                    torch.nn.utils.clip_grad_norm_(w.parameters(), 2.0)
                    opt.step()
                if diverged:
                    break

        dt = round(time.time() - t0, 1)
        if diverged:
            res = {"status": "diverged_nan", "sec": dt}
            print(f"[{label:38s}] ({dt:5.1f}s) | DIVERGED (NaN)")
        else:
            res = eval_all(w.base, pr_tr_g, pr_te_g)
            res["sec"] = dt
            res["tr_sce"] = round(float(np.mean(sces)), 4) if sces else 0.0
            res["tr_bce"] = round(float(np.mean(edgs)), 4) if edgs else 0.0
            res["tr_deg"] = round(float(np.mean(degs)), 4) if degs else 0.0
            if res["status"] == "ok":
                print(
                    f"[{label:38s}] ({dt:5.1f}s) | FeatR2={res['feat_r2']:.4f} | "
                    f"DegR2(L/M)={res['deg_r2_lin']:+.4f}/{res['deg_r2_mlp']:+.4f} | "
                    f"MD={res['mean_dist_r2']:.4f} | Rand={res['rand_cos_auc']:.4f}/{res['rand_mlp_auc']:.4f} | "
                    f"2hop={res['hop2_cos_auc']:.4f}/{res['hop2_mlp_auc']:.4f}"
                )
            else:
                print(f"[{label:38s}] ({dt:5.1f}s) | {res['status']}")
        results["runs"][label] = res
        del w; torch.cuda.empty_cache()

    # Block 1: Frozen architecture expressivity (0 epochs)
    run_exp("Frozen Mean (graphist.pt)",            "mean",        True,  0.0, 0.0, 0.0, epochs=0)
    run_exp("Frozen Mean (rand init)",              "mean",        False, 0.0, 0.0, 0.0, epochs=0)
    run_exp("Frozen RawSum (rand init)",            "sum",         False, 0.0, 0.0, 0.0, epochs=0)
    run_exp("Frozen VNSafeSum (rand init)",         "vn_safe_sum", False, 0.0, 0.0, 0.0, epochs=0)
    run_exp("Frozen VNSafeSum (graphist.pt)",       "vn_safe_sum", True,  0.0, 0.0, 0.0, epochs=0)

    # Block 2: Pure-Degree ceiling test (15 epochs — isolates deg_inv vs graphist.pt inertia)
    run_exp("PureDeg | Mean (graphist.pt)",         "mean",        True,  0.0, 0.0, 1.0, epochs=15)
    run_exp("PureDeg | Mean (rand init)",           "mean",        False, 0.0, 0.0, 1.0, epochs=15)
    run_exp("PureDeg | RawSum (rand init)",         "sum",         False, 0.0, 0.0, 1.0, epochs=15)
    run_exp("PureDeg | VNSafeSum (rand init)",      "vn_safe_sum", False, 0.0, 0.0, 1.0, epochs=15)
    run_exp("PureDeg | VNSafeSum (graphist.pt)",    "vn_safe_sum", True,  0.0, 0.0, 1.0, epochs=15)

    # Block 3: E6 Feasibility — Full Two-View SCE + Observed GAE (+ Deg)
    run_exp("ArmB GAE | Mean (graphist.pt)",        "mean",        True,  1.0, 3.0, 0.0, epochs=15)
    run_exp("ArmB GAE | VNSafeSum (graphist.pt)",   "vn_safe_sum", True,  1.0, 3.0, 0.0, epochs=15)
    run_exp("GAE+Deg  | VNSafeSum (graphist.pt)",   "vn_safe_sum", True,  1.0, 3.0, 3.0, epochs=15)
    run_exp("GAE+Deg  | VNSafeSum (rand init)",     "vn_safe_sum", False, 1.0, 3.0, 3.0, epochs=15)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved E3b results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
