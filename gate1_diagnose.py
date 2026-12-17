import glob, json, os, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, r2_score
from torch_geometric.data import Batch
from torch_geometric.transforms import Compose, ToUndirected

sys.path.insert(0, "./src/train")
from models import build_model
from utils import NormalizeData, AddVirtualNode, set_random_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = "./checkpoints/graphist.pt"
NORM_JSON = "./data/tcga/normalization.json"
PT_GLOB = "./data/graph-pannuke/data/fold_1/*.pt"
SEED = 0

class Args:
    encoder = "acm_gin"; decoder = "acm_gin"; drop_edge_rate = 0.0
    mask_rate = 0.5; replace_rate = 0.1; num_hidden = 512; num_layers = 5
    num_heads = 4; num_out_heads = 1; num_edge_features = 1; residual = None
    attn_drop = 0.1; in_drop = 0.2; norm = None; negative_slope = 0.2
    batchnorm = False; activation = "prelu"; loss_fn = "sce"; alpha_l = 3
    concat_hidden = True; num_features = 96

def get_real_edges_and_deg(batch, edge_mask_rate=0.0):
    ei, ea, bv, ptr = batch.edge_index, batch.edge_attr, batch.batch, batch.ptr
    num_nodes = batch.x.size(0)
    dev = ei.device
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
        masked_keys = uniq_keys[torch.randperm(m_u, device=dev)[:n_m]]
        keep_m = ~(real_m & torch.isin(e_key, masked_keys))
    else:
        masked_keys = uniq_keys  # for full-graph eval
        keep_m = torch.ones(ei.size(1), dtype=torch.bool, device=dev)

    use_ei, use_ea = ei[:, keep_m], ea[keep_m]
    kept_keys = torch.unique(e_key[real_m & keep_m])
    ka, kb = kept_keys // num_nodes, kept_keys % num_nodes
    deg_obs = torch.bincount(torch.cat([ka, kb]), minlength=num_nodes).float()

    # Sample strictly within-graph non-edges matching len(masked_keys)
    pos_u, pos_v = masked_keys // num_nodes, masked_keys % num_nodes
    pos_g = bv[pos_u]
    starts = ptr[pos_g]
    lens = (ptr[pos_g + 1] - 1) - starts
    rep_s, rep_l = starts.repeat(8), lens.repeat(8)
    ok = rep_l >= 2
    rep_s, rep_l = rep_s[ok], rep_l[ok]
    ru = rep_s + torch.minimum((torch.rand(len(rep_s), device=dev) * rep_l).long(), rep_l - 1)
    rv = rep_s + torch.minimum((torch.rand(len(rep_s), device=dev) * rep_l).long(), rep_l - 1)
    diff = ru != rv
    ru, rv = ru[diff], rv[diff]
    nk = torch.minimum(ru, rv) * num_nodes + torch.maximum(ru, rv)
    nk = torch.unique(nk[~torch.isin(nk, uniq_keys)])
    k = min(nk.numel(), masked_keys.numel())
    nk = nk[torch.randperm(nk.numel(), device=dev)[:k]]
    neg_u, neg_v = nk // num_nodes, nk % num_nodes
    return use_ei, use_ea, deg_obs, ~is_vn, (pos_u, pos_v, neg_u, neg_v)

class DiagWrapper(nn.Module):
    def __init__(self, base, use_ln=True):
        super().__init__()
        self.base = base
        self.rep_norm = nn.LayerNorm(512) if use_ln else nn.Identity()
        self.edge_head = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1))
        self.deg_head = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1))

    def pair_logits(self, z, u, v):
        hu, hv = z[u], z[v]
        return self.edge_head(torch.cat([hu * hv, (hu - hv).abs()], dim=-1)).squeeze(-1)

    def step_losses(self, batch, mask_rate=0.0, edge_mask_rate=0.0, use_sce=False, use_edge=False, use_deg=False):
        x, vn_idx = batch.x, batch.ptr[1:] - 1
        if mask_rate > 0.0:
            use_x, (m_nodes, _) = self.base.encoding_mask_noise(x, mask_rate, vn_idx)
        else:
            use_x, m_nodes = x, torch.empty(0, dtype=torch.long, device=x.device)

        use_ei, use_ea, deg_obs, real_m, (pu, pv, nu, nv) = get_real_edges_and_deg(batch, edge_mask_rate)
        enc_rep, all_h = self.base.encoder(use_x, use_ei, use_ea, return_hidden=True)
        if self.base._concat_hidden:
            enc_rep = torch.cat(all_h, dim=1)
        rep = self.base.encoder_to_decoder(enc_rep)
        z = self.rep_norm(rep)

        l_sce = torch.zeros((), device=x.device)
        if use_sce and m_nodes.numel() > 0:
            rep_attr = rep.clone(); rep_attr[m_nodes] = 0.0
            recon = self.base.decoder(rep_attr, use_ei, use_ea)
            l_sce = self.base.criterion(recon[m_nodes], x[m_nodes])

        l_edge, e_auc = torch.zeros((), device=x.device), float("nan")
        if use_edge and pu.numel() > 0 and nu.numel() > 0:
            pl, nl = self.pair_logits(z, pu, pv), self.pair_logits(z, nu, nv)
            logits = torch.cat([pl, nl])
            y = torch.cat([torch.ones_like(pl), torch.zeros_like(nl)])
            l_edge = F.binary_cross_entropy_with_logits(logits, y)
            e_auc = float(roc_auc_score(y.detach().cpu().numpy(), logits.detach().cpu().numpy()))

        l_deg, d_r2 = torch.zeros((), device=x.device), float("nan")
        if use_deg:
            dt = deg_obs[real_m]
            mu_d = dt.mean().detach()
            sd_d = dt.std().detach().clamp(min=1e-4)
            dp = self.deg_head(z[real_m]).squeeze(-1)
            l_deg = F.mse_loss(dp, (dt - mu_d) / sd_d)
            d_r2 = float(r2_score(dt.cpu().numpy(), (dp.detach() * sd_d + mu_d).cpu().numpy()))

        return l_sce, l_edge, l_deg, e_auc, d_r2, rep

def eval_unmasked(w, batch, fixed_pairs, deg_full, real_m):
    w.eval()
    pu, pv, nu, nv = fixed_pairs
    with torch.no_grad():
        rep = w.base.embed(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        z = w.rep_norm(rep)
        logits = torch.cat([w.pair_logits(z, pu, pv), w.pair_logits(z, nu, nv)]).cpu().numpy()
        y = np.concatenate([np.ones(len(pu)), np.zeros(len(nu))])
        auc = float(roc_auc_score(y, logits))
        dp = w.deg_head(z[real_m]).squeeze(-1).cpu().numpy()
        dt = deg_full[real_m].cpu().numpy()
        r2_raw = float(r2_score(dt, dp * dt.std() + dt.mean()))
        corr = float(np.corrcoef(dt, dp)[0, 1]) if dp.std() > 1e-8 else 0.0
        r2_corr = corr * corr
    return auc, r2_raw, r2_corr

def fresh(use_ln=True):
    set_random_seed(SEED)
    base = build_model(Args()).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    base.load_state_dict(ckpt["model_state_dict"], strict=True)
    return DiagWrapper(base, use_ln=use_ln).to(DEVICE)

with open(NORM_JSON) as f:
    scale_vals = json.load(f)
tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])
pts = sorted(glob.glob(PT_GLOB))
tr_b = Batch.from_data_list([tfm(torch.load(fp, weights_only=False)) for fp in pts[:100]]).to(DEVICE)
va_b = Batch.from_data_list([tfm(torch.load(fp, weights_only=False)) for fp in pts[100:200]]).to(DEVICE)

set_random_seed(SEED)
_, _, tr_deg_full, tr_real_m, tr_fixed_pairs = get_real_edges_and_deg(tr_b, 0.0)
_, _, va_deg_full, va_real_m, va_fixed_pairs = get_real_edges_and_deg(va_b, 0.0)

# --- 0. REPRESENTATION SCALE & GRADIENT NORM AUDIT ---
print("=== 0. REP SCALE & PER-LOSS ENCODER GRAD NORM AUDIT ===")
for use_ln in (False, True):
    w = fresh(use_ln=use_ln)
    l_sce, l_edge, l_deg, _, _, rep = w.step_losses(tr_b, mask_rate=0.5, edge_mask_rate=0.3, use_sce=True, use_edge=True, use_deg=True)
    if not use_ln:
        dim_sd = rep.detach().std(dim=0)
        print(f"  Raw rep stats: mean={rep.mean():.3f} | std={rep.std():.3f} | abs_max={rep.abs().max():.2f} | per-dim std min/p50/max = {dim_sd.min():.4f} / {dim_sd.median():.4f} / {dim_sd.max():.4f}")
    norms = {}
    for name, loss in [("SCE", l_sce), ("EdgeBCE", l_edge), ("DegMSE", l_deg)]:
        w.zero_grad()
        loss.backward(retain_graph=True)
        gn = sum(p.grad.detach().pow(2).sum().item() for p in w.base.encoder.parameters() if p.grad is not None) ** 0.5
        norms[name] = gn
    print(f"  use_ln={str(use_ln):5s} | enc grad norms -> SCE={norms['SCE']:.4f} | EdgeBCE={norms['EdgeBCE']:.4f} | DegMSE={norms['DegMSE']:.4f}")
    del w

def run_diag(title, use_ln, mask_rate, edge_mask_rate, w_sce, w_edge, w_deg, lr_bb=1e-4, lr_hd=1e-3, steps=150):
    print(f"\n=== {title} ===")
    w = fresh(use_ln=use_ln)
    bb_params = list(w.base.parameters())
    hd_params = list(w.rep_norm.parameters()) + list(w.edge_head.parameters()) + list(w.deg_head.parameters())
    opt = torch.optim.AdamW([{"params": bb_params, "lr": lr_bb}, {"params": hd_params, "lr": lr_hd}], weight_decay=1e-4)
    for st in range(steps + 1):
        w.train()
        opt.zero_grad()
        ls, le, ld, ea, dr, _ = w.step_losses(tr_b, mask_rate=mask_rate, edge_mask_rate=edge_mask_rate,
                                              use_sce=(w_sce>0), use_edge=(w_edge>0), use_deg=(w_deg>0))
        loss = w_sce * ls + w_edge * le + w_deg * ld
        if st > 0:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(w.parameters(), 2.0)
            opt.step()
        if st in (0, 50, 100, steps):
            print(f"  step {st:3d} | SCE={ls.item():.4f} | EdgeBCE={le.item():.4f} (AUC={ea:.4f}) | DegMSE={ld.item():.4f} (R2={dr:+.4f})")
    tr_auc, tr_r2, tr_pr2 = eval_unmasked(w, tr_b, tr_fixed_pairs, tr_deg_full, tr_real_m)
    va_auc, va_r2, va_pr2 = eval_unmasked(w, va_b, va_fixed_pairs, va_deg_full, va_real_m)
    print(f"  [UNMASKED embed()] TRAIN: EdgeAUC={tr_auc:.4f}, DegR2={tr_r2:+.4f} (r2={tr_pr2:.4f}) | UNSEEN VAL: EdgeAUC={va_auc:.4f}, DegR2={va_r2:+.4f} (r2={va_pr2:.4f})")
    del w, opt; torch.cuda.empty_cache()

# --- 1. Pure Edge-Only: Raw rep (lr=1e-4) vs LayerNorm(rep) (head lr=1e-3) ---
run_diag("DIAG 1A: PURE EDGE-ONLY | Raw rep, uniform lr=1e-4, mask=0, edge_mask=0.3", False, 0.0, 0.3, 0.0, 1.0, 0.0, lr_bb=1e-4, lr_hd=1e-4)
run_diag("DIAG 1B: PURE EDGE-ONLY | LayerNorm(rep), bb=1e-4/hd=1e-3, mask=0, edge_mask=0.3", True, 0.0, 0.3, 0.0, 1.0, 0.0, lr_bb=1e-4, lr_hd=1e-3)

# --- 2. Pure Edge-Only WITH 50% node masking ---
run_diag("DIAG 2: PURE EDGE-ONLY WITH 50% NODE MASK | LayerNorm(rep), mask=0.5, edge_mask=0.3", True, 0.5, 0.3, 0.0, 1.0, 0.0, lr_bb=1e-4, lr_hd=1e-3)

# --- 3. Pure Degree-Only Generalization (100 train vs 100 UNSEEN val) ---
run_diag("DIAG 3: PURE DEGREE-ONLY GENERALIZATION | LayerNorm(rep), mask=0, edge_mask=0", True, 0.0, 0.0, 0.0, 0.0, 1.0, lr_bb=1e-4, lr_hd=1e-3)

# --- 4. Fixed Arm B Joint (LayerNorm + 1e-3 head lr + 1:1:1 weights) ---
run_diag("DIAG 4: FIXED ARM B JOINT | LayerNorm(rep), bb=1e-4/hd=1e-3, mask=0.5, edge_mask=0.3", True, 0.5, 0.3, 1.0, 1.0, 1.0, lr_bb=1e-4, lr_hd=1e-3)
