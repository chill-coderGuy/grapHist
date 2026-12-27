import glob, json, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected
from torch_geometric.utils import scatter

sys.path.insert(0, "./src/train")
from models import build_model
from utils import AddVirtualNode, NormalizeData, set_random_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_JSON = "./data/tcga/normalization.json"
SEED = 0


class Args:
    encoder = "acm_gin"; decoder = "acm_gin"; drop_edge_rate = 0.0
    mask_rate = 0.5; replace_rate = 0.1; num_hidden = 512; num_layers = 5
    num_heads = 4; num_out_heads = 1; num_edge_features = 1; residual = None
    attn_drop = 0.1; in_drop = 0.2; norm = None; negative_slope = 0.2
    batchnorm = False; activation = "prelu"; loss_fn = "sce"; alpha_l = 3
    concat_hidden = True; num_features = 96


def patch_conv(model_base, aggr_mode, weight_mode, scale_c=6.0):
    def make_forward(owner):
        def _forward(self, x, edge_index, edge_weight=None, size=None):
            if isinstance(x, torch.Tensor):
                x = (x, x)
            ew = edge_weight.view(-1)
            vn_idx = owner._vn_idx
            is_vn = torch.zeros(x[1].size(0), dtype=torch.bool, device=ew.device)
            is_vn[vn_idx] = True
            is_vn_edge = is_vn[edge_index[0]] | is_vn[edge_index[1]]

            if weight_mode == "orig":
                w = ew
            elif weight_mode == "unit_no_vn":
                w = torch.where(is_vn_edge, torch.zeros_like(ew), torch.ones_like(ew))
            elif weight_mode == "unit_vn1":
                w = torch.ones_like(ew)
            elif weight_mode == "pos_dist_vn1":
                # Positive real weights via sigmoid(z-scored dist), VN weight = 1.0
                w = torch.where(is_vn_edge, torch.ones_like(ew), torch.sigmoid(ew))
            else:
                raise ValueError(weight_mode)

            out = self.propagate(edge_index, x=x, edge_weight=w, size=size)
            deg = scatter(w, edge_index[1], 0, out.size(0), reduce="sum")
            if aggr_mode == "mean":
                inv = 1.0 / deg
                inv.masked_fill_(~torch.isfinite(inv), 0.0)
                out = inv.view(-1, 1) * out
            elif aggr_mode == "scaled_sum":
                scale = torch.full_like(deg, scale_c)
                scale[vn_idx] = deg[vn_idx].clamp(min=1.0)
                out = (1.0 / scale).view(-1, 1) * out

            x_r = x[1]
            out_lp = self.nn_lowpass((x_r + out) / 2.0)
            out_hp = self.nn_highpass((x_r - out) / 2.0)
            out_fp = self.nn_fullpass(x_r)
            a = torch.concat([
                self.sigmoid(self.nn_lowpass_proj(out_lp)),
                self.sigmoid(self.nn_highpass_proj(out_hp)),
                self.sigmoid(self.nn_fullpass_proj(out_fp)),
            ], dim=1)
            a = self.softmax(self.nn_mix(a / self.T))
            return a[:, 0:1] * out_lp + a[:, 1:2] * out_hp + a[:, 2:3] * out_fp
        return _forward

    for mod in (model_base.encoder, model_base.decoder):
        for conv in mod.ACM_convs:
            conv.forward = types.MethodType(make_forward(model_base), conv)


def real_deg(batch):
    ei, ptr = batch.edge_index, batch.ptr
    n = batch.x.size(0)
    is_vn = torch.zeros(n, dtype=torch.bool, device=ei.device)
    is_vn[ptr[1:] - 1] = True
    m = (~is_vn[ei[0]]) & (~is_vn[ei[1]]) & (ei[0] != ei[1])
    keys = torch.unique(torch.minimum(ei[0][m], ei[1][m]).long() * n + torch.maximum(ei[0][m], ei[1][m]).long())
    d = torch.bincount(torch.cat([keys // n, keys % n]), minlength=n).float()
    return d, ~is_vn


def eval_deg(base, pr_tr, pr_te):
    def get_hd(graphs):
        base.eval()
        Hs, Ds = [], []
        with torch.no_grad():
            for b in DataLoader(graphs, batch_size=256, shuffle=False):
                b = b.to(DEVICE)
                base._vn_idx = b.ptr[1:] - 1
                d, rm = real_deg(b)
                rep = base.embed(b.x, b.edge_index, b.edge_attr, b.batch)
                Hs.append(rep[rm].cpu().numpy()); Ds.append(d[rm].cpu().numpy())
        return np.vstack(Hs), np.concatenate(Ds)

    Htr, dtr = get_hd(pr_tr); Hte, dte = get_hd(pr_te)
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
    Htr_s, Hte_s = (Htr - mu) / sd, (Hte - mu) / sd

    A = Htr_s.T @ Htr_s + 10.0 * np.eye(512, dtype=np.float32)
    W = np.linalg.solve(A, Htr_s.T @ (dtr - dtr.mean()))
    r2_lin = float(r2_score(dte, Hte_s @ W + dtr.mean()))

    set_random_seed(SEED)
    Xt, yt = torch.from_numpy(Htr_s).to(DEVICE), torch.from_numpy(dtr).to(DEVICE).unsqueeze(1)
    mod = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(15):
        perm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt), 1024):
            idx = perm[i:i + 1024]; opt.zero_grad(); F.mse_loss(mod(Xt[idx]), yt[idx]).backward(); opt.step()
    with torch.no_grad():
        r2_mlp = float(r2_score(dte, mod(torch.from_numpy(Hte_s).to(DEVICE)).cpu().numpy().ravel()))
    return r2_lin, r2_mlp


with open(NORM_JSON) as f:
    scale_vals = json.load(f)
tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])
tr_g = [tfm(torch.load(fp, weights_only=False)) for fp in sorted(glob.glob("./data/graph-pannuke/data/fold_1/*.pt"))[:2000]]
f2 = sorted(glob.glob("./data/graph-pannuke/data/fold_2/*.pt"))[:1500]
pr_tr = [tfm(torch.load(fp, weights_only=False)) for fp in f2[:1000]]
pr_te = [tfm(torch.load(fp, weights_only=False)) for fp in f2[1000:1500]]

for label, aggr, wmode in [
    ("1. Mean + unit_no_vn (tests deg_inv)",      "mean",       "unit_no_vn"),
    ("2. Sum  + unit_no_vn (pure GIN)",           "scaled_sum", "unit_no_vn"),
    ("3. Sum  + unit_vn1   (VN fixed to 1.0)",    "scaled_sum", "unit_vn1"),
    ("4. Sum  + pos_dist_vn1 (sigmoid dist)",     "scaled_sum", "pos_dist_vn1"),
]:
    t0 = time.time()
    set_random_seed(SEED)
    base = build_model(Args()).to(DEVICE)
    patch_conv(base, aggr, wmode)
    head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.AdamW([{"params": base.parameters(), "lr": 3e-4}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    for _ in range(15):
        base.train(); head.train()
        for b in DataLoader(tr_g, batch_size=64, shuffle=True):
            b = b.to(DEVICE); opt.zero_grad()
            base._vn_idx = b.ptr[1:] - 1
            d, rm = real_deg(b)
            rep = base.embed(b.x, b.edge_index, b.edge_attr, b.batch)
            dt = d[rm]; y = (dt - dt.mean().detach()) / dt.std().detach().clamp(min=1e-4)
            F.mse_loss(head(rep[rm]).squeeze(-1), y).backward()
            torch.nn.utils.clip_grad_norm_(list(base.parameters()) + list(head.parameters()), 2.0)
            opt.step()
    rl, rm = eval_deg(base, pr_tr, pr_te)
    print(f"[{label:40s}] ({time.time()-t0:4.1f}s) | Unseen DegR2 (Lin/MLP) = {rl:+.4f} / {rm:+.4f}")
