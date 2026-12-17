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
N_GRAPHS = 100
SEED = 0

class Args:
    encoder = "acm_gin"; decoder = "acm_gin"; drop_edge_rate = 0.0
    mask_rate = 0.5; replace_rate = 0.1; num_hidden = 512; num_layers = 5
    num_heads = 4; num_out_heads = 1; num_edge_features = 1; residual = None
    attn_drop = 0.1; in_drop = 0.2; norm = None; negative_slope = 0.2
    batchnorm = False; activation = "prelu"; loss_fn = "sce"; alpha_l = 3
    concat_hidden = True; num_features = 96

class GrASPWrapper(nn.Module):
    def __init__(self, base_model, hidden_dim=512, edge_mask_rate=0.3):
        super().__init__()
        self.base = base_model
        self.edge_mask_rate = edge_mask_rate
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.deg_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def _pair_logits(self, rep, u, v):
        hu, hv = rep[u], rep[v]
        pf = torch.cat([hu * hv, (hu - hv).abs()], dim=-1)
        return self.edge_head(pf).squeeze(-1)

    @staticmethod
    def _sample_bidirectional_mask_and_negs(edge_index, edge_attr, batch_vec, ptr, num_nodes, edge_mask_rate, verify=False):
        device = edge_index.device
        vn_idx = ptr[1:] - 1
        is_vn = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        is_vn[vn_idx] = True

        u, v = edge_index[0], edge_index[1]
        real_mask = (~is_vn[u]) & (~is_vn[v]) & (u != v)
        e_a = torch.minimum(u, v)
        e_b = torch.maximum(u, v)
        e_key = e_a.long() * num_nodes + e_b.long()

        uniq_real_keys = torch.unique(e_key[real_mask])
        m_uniq = uniq_real_keys.numel()

        if edge_mask_rate > 0.0 and m_uniq > 0:
            n_mask = max(1, int(edge_mask_rate * m_uniq))
            perm = torch.randperm(m_uniq, device=device)
            masked_keys = uniq_real_keys[perm[:n_mask]]
            drop_mask = real_mask & torch.isin(e_key, masked_keys)
            keep_mask = ~drop_mask
        else:
            masked_keys = torch.empty(0, dtype=torch.long, device=device)
            keep_mask = torch.ones(edge_index.size(1), dtype=torch.bool, device=device)

        use_edge_index = edge_index[:, keep_mask]
        use_edge_attr = edge_attr[keep_mask]

        # Exact undirected real degree on the observed (masked) graph fed to the encoder
        kept_real_keys = torch.unique(e_key[real_mask & keep_mask])
        ka, kb = kept_real_keys // num_nodes, kept_real_keys % num_nodes
        deg_obs = torch.bincount(torch.cat([ka, kb]), minlength=num_nodes).float()

        # Vectorized strictly within-graph negative sampling (zero VN, zero self-loops, zero true edges)
        if masked_keys.numel() > 0:
            pos_u = masked_keys // num_nodes
            pos_v = masked_keys % num_nodes
            pos_g = batch_vec[pos_u]
            starts = ptr[pos_g]
            lens = (ptr[pos_g + 1] - 1) - starts  # real nodes only

            oversample = 6
            rep_s = starts.repeat(oversample)
            rep_l = lens.repeat(oversample)
            ok = rep_l >= 2
            rep_s, rep_l = rep_s[ok], rep_l[ok]
            ru = rep_s + torch.minimum((torch.rand(len(rep_s), device=device) * rep_l).long(), rep_l - 1)
            rv = rep_s + torch.minimum((torch.rand(len(rep_s), device=device) * rep_l).long(), rep_l - 1)
            diff = ru != rv
            ru, rv = ru[diff], rv[diff]
            na, nb = torch.minimum(ru, rv), torch.maximum(ru, rv)
            n_key = na * num_nodes + nb
            not_edge = ~torch.isin(n_key, uniq_real_keys)
            n_key = torch.unique(n_key[not_edge])
            k = min(n_key.numel(), masked_keys.numel())
            sel = torch.randperm(n_key.numel(), device=device)[:k]
            n_key = n_key[sel]
            neg_u, neg_v = n_key // num_nodes, n_key % num_nodes
        else:
            pos_u = pos_v = neg_u = neg_v = torch.empty(0, dtype=torch.long, device=device)

        if verify and masked_keys.numel() > 0:
            # 1. Zero reverse-edge leakage
            kept_u, kept_v = use_edge_index[0], use_edge_index[1]
            kept_canon = torch.minimum(kept_u, kept_v).long() * num_nodes + torch.maximum(kept_u, kept_v).long()
            assert not torch.isin(masked_keys, kept_canon).any(), "REVERSE-EDGE LEAK DETECTED!"
            # 2. Zero virtual-node contamination in pos/neg edges
            assert not (is_vn[pos_u].any() or is_vn[pos_v].any()), "VN IN POS EDGES!"
            assert not (is_vn[neg_u].any() or is_vn[neg_v].any()), "VN IN NEG EDGES!"
            # 3. Strictly within-graph negatives & zero true-edge collisions
            assert (batch_vec[neg_u] == batch_vec[neg_v]).all(), "CROSS-GRAPH NEGATIVE!"
            assert not torch.isin(neg_u * num_nodes + neg_v, uniq_real_keys).any(), "TRUE EDGE IN NEGATIVES!"
            n_iso = int((deg_obs[~is_vn] == 0).sum().item())
            print(f"  [ASSERT PASS] uniq_real={m_uniq} | masked_pos={len(pos_u)} | within_graph_neg={len(neg_u)} | isolated_real_nodes={n_iso}")

        return use_edge_index, use_edge_attr, deg_obs, ~is_vn, (pos_u, pos_v, neg_u, neg_v)

    def forward_step(self, batch, lam_sce=1.0, lam_edge=0.5, lam_deg=0.5, mask_rate=None, edge_mask_rate=None, verify=False):
        m_rate = self.base._mask_rate if mask_rate is None else mask_rate
        e_rate = self.edge_mask_rate if edge_mask_rate is None else edge_mask_rate
        x, ei, ea = batch.x, batch.edge_index, batch.edge_attr
        vn_idx = batch.ptr[1:] - 1

        if m_rate > 0.0:
            use_x, (mask_nodes, _) = self.base.encoding_mask_noise(x, m_rate, vn_idx)
        else:
            use_x = x
            mask_nodes = torch.empty(0, dtype=torch.long, device=x.device)

        use_ei, use_ea, deg_obs, real_node_mask, (pu, pv, nu, nv) = self._sample_bidirectional_mask_and_negs(
            ei, ea, batch.batch, batch.ptr, x.size(0), e_rate, verify=verify
        )

        enc_rep, all_hidden = self.base.encoder(use_x, use_ei, use_ea, return_hidden=True)
        if self.base._concat_hidden:
            enc_rep = torch.cat(all_hidden, dim=1)
        rep = self.base.encoder_to_decoder(enc_rep)
        assert torch.isfinite(rep).all(), "NaN/Inf in encoder rep (check isolated-node division in acm_gin)!"

        # 1. SCE attribute reconstruction on CLONED rep (never mutate rep before struct heads)
        if lam_sce > 0.0 and mask_nodes.numel() > 0:
            rep_attr = rep.clone()
            rep_attr[mask_nodes] = 0.0
            recon = self.base.decoder(rep_attr, use_ei, use_ea)
            loss_sce = self.base.criterion(recon[mask_nodes], x[mask_nodes])
        else:
            loss_sce = torch.zeros((), device=x.device)

        # 2. Bidirectional Edge BCE on pre-remask 512-d rep
        if lam_edge > 0.0 and pu.numel() > 0 and nu.numel() > 0:
            pos_logits = self._pair_logits(rep, pu, pv)
            neg_logits = self._pair_logits(rep, nu, nv)
            logits = torch.cat([pos_logits, neg_logits], dim=0)
            targets = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)], dim=0)
            loss_edge = F.binary_cross_entropy_with_logits(logits, targets)
            edge_auc = float(roc_auc_score(targets.detach().cpu().numpy(), logits.detach().cpu().numpy()))
        else:
            loss_edge = torch.zeros((), device=x.device)
            edge_auc = float("nan")

        # 3. Degree regression on pre-remask 512-d rep (real nodes only; target = deg_obs)
        if lam_deg > 0.0:
            d_true = deg_obs[real_node_mask]
            d_pred_norm = self.deg_head(rep[real_node_mask]).squeeze(-1)
            d_true_norm = (d_true - 5.0) / 1.25
            loss_deg = F.mse_loss(d_pred_norm, d_true_norm)
            d_pred = d_pred_norm.detach().cpu().numpy() * 1.25 + 5.0
            d_np = d_true.detach().cpu().numpy()
            deg_mse_raw = float(np.mean((d_pred - d_np) ** 2))
            deg_r2 = float(r2_score(d_np, d_pred))
        else:
            loss_deg = torch.zeros((), device=x.device)
            deg_mse_raw = float("nan")
            deg_r2 = float("nan")

        total = lam_sce * loss_sce + lam_edge * loss_edge + lam_deg * loss_deg
        return total, {
            "sce": float(loss_sce.item()), "edge_bce": float(loss_edge.item()),
            "edge_auc": edge_auc, "deg_mse": deg_mse_raw, "deg_r2": deg_r2,
        }

# Load fixed 100 PanNuke graphs with exact pretrain.py transforms
with open(NORM_JSON) as f:
    scale_vals = json.load(f)
tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])
pts = sorted(glob.glob(PT_GLOB))[:N_GRAPHS]
graphs = [tfm(torch.load(fp, weights_only=False)) for fp in pts]
batch = Batch.from_data_list(graphs).to(DEVICE)

# Check virtual_node_index batching parity
vn_ptr = batch.ptr[1:] - 1
vn_attr = getattr(batch, "virtual_node_index", None)
vn_match = (vn_attr is not None) and torch.equal(vn_attr.view(-1), vn_ptr)
print(f"\nLoaded {N_GRAPHS} graphs | total_nodes={batch.x.size(0)} (real={batch.x.size(0)-N_GRAPHS}) | virtual_node_index matches ptr-1: {vn_match}")

def load_fresh_wrapper():
    set_random_seed(SEED)
    base = build_model(Args()).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    base.load_state_dict(ckpt["model_state_dict"], strict=True)
    return GrASPWrapper(base, hidden_dim=512, edge_mask_rate=0.3).to(DEVICE)

# --- CHECK A: Full Arm B Joint Objective (200 steps on fixed 100-graph batch) ---
print("\n=== CHECK A: ARM B JOINT OVERFIT (SCE + 0.5*EdgeBCE + 0.5*DegMSE, lr=1e-4) ===")
wA = load_fresh_wrapper()
optA = torch.optim.AdamW(wA.parameters(), lr=1e-4, weight_decay=1e-4)
t0 = time.time()
for step in range(201):
    wA.train()
    optA.zero_grad()
    loss, m = wA.forward_step(batch, lam_sce=1.0, lam_edge=0.5, lam_deg=0.5, mask_rate=0.5, edge_mask_rate=0.3, verify=(step == 0))
    if step > 0:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wA.parameters(), 2.0)
        optA.step()
    if step in (0, 25, 50, 100, 150, 200):
        print(f"  step {step:3d} | SCE={m['sce']:.4f} | EdgeBCE={m['edge_bce']:.4f} (AUC={m['edge_auc']:.4f}) | DegMSE={m['deg_mse']:.4f} (R2={m['deg_r2']:+.4f})")

# Clean unmasked inference check via exact model.embed()
wA.eval()
with torch.no_grad():
    rep_clean = wA.base.embed(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    _, _, deg_full, real_m, _ = wA._sample_bidirectional_mask_and_negs(batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, batch.x.size(0), 0.0)
    d_pred_clean = wA.deg_head(rep_clean[real_m]).squeeze(-1).cpu().numpy() * 1.25 + 5.0
    d_full_np = deg_full[real_m].cpu().numpy()
    _, _, _, _, (pu, pv, nu, nv) = wA._sample_bidirectional_mask_and_negs(batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, batch.x.size(0), 0.3)
    logits_clean = torch.cat([wA._pair_logits(rep_clean, pu, pv), wA._pair_logits(rep_clean, nu, nv)]).cpu().numpy()
    y_clean = np.concatenate([np.ones(len(pu)), np.zeros(len(nu))])
    print(f"  [UNMASKED embed() CHECK] Full-graph Deg R2={r2_score(d_full_np, d_pred_clean):+.4f} | Edge AUC={roc_auc_score(y_clean, logits_clean):.4f} ({time.time()-t0:.1f}s)")
del wA, optA; torch.cuda.empty_cache()

# --- CHECK B: Pure Degree-Counting Stress Check (isolates acm_gin degree-normalization confound) ---
print("\n=== CHECK B: PURE DEGREE-ONLY STRESS CHECK (mask=0, edge_mask=0, DegMSE only, lr=1e-4) ===")
wB = load_fresh_wrapper()
optB = torch.optim.AdamW(wB.parameters(), lr=1e-4, weight_decay=1e-4)
for step in range(151):
    wB.train()
    optB.zero_grad()
    loss, m = wB.forward_step(batch, lam_sce=0.0, lam_edge=0.0, lam_deg=1.0, mask_rate=0.0, edge_mask_rate=0.0)
    if step > 0:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wB.parameters(), 2.0)
        optB.step()
    if step in (0, 25, 50, 100, 150):
        print(f"  step {step:3d} | DegMSE={m['deg_mse']:.4f} (R2={m['deg_r2']:+.4f})")
