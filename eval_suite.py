import argparse, glob, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from torch_geometric.transforms import Compose, ToUndirected

sys.path.insert(0, "./src/train")
from models import build_model
from utils import AddVirtualNode, NormalizeData

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NORM_JSON = "./data/tcga/normalization.json"
PANNUKE_ROOT = "./data/graph-pannuke/data"
NUCLS_PT_DIR = "./data/graph-nucls/data"
NUCLS_SPLIT_DIR = "./data/graph-nucls/splits"
BRACS_META_CSV = "./data/graph-bracs/metadata.csv"
BRACS_DATA_ROOT = "./data"
FOLDS = ["fold_1", "fold_2", "fold_3"]
MAX_NODES_PER_BATCH = 15000
SEED = 0


def set_seed(s=0):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class Args:
    encoder = "acm_gin"; decoder = "acm_gin"; drop_edge_rate = 0.0
    mask_rate = 0.5; replace_rate = 0.1; num_hidden = 512; num_layers = 5
    num_heads = 4; num_out_heads = 1; num_edge_features = 1; residual = None
    attn_drop = 0.1; in_drop = 0.2; norm = None; negative_slope = 0.2
    batchnorm = False; activation = "prelu"; loss_fn = "sce"; alpha_l = 3
    concat_hidden = True; num_features = 96


def load_model(ckpt_path):
    model = build_model(Args()).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def prep_graph(g, tfm):
    gt = g.clone()
    if getattr(gt, "edge_attr", None) is not None and gt.edge_attr.ndim == 1:
        gt.edge_attr = gt.edge_attr.unsqueeze(-1)
    return tfm(gt)


@torch.no_grad()
def embed_graphs_node_level(model, pt_files, tfm):
    """Returns list of (raw_graph, H_real_nodes [N, 512], filename) with VN stripped."""
    out = []
    buf_raw, buf_tfm, buf_fn, buf_n = [], [], [], 0

    def flush():
        if not buf_tfm:
            return
        batch = Batch.from_data_list(buf_tfm).to(DEVICE)
        rep = model.embed(batch.x, batch.edge_index, batch.edge_attr, batch.batch).cpu().numpy().astype(np.float32)
        ptr = batch.ptr.cpu().numpy()
        for gi, (g_raw, fn) in enumerate(zip(buf_raw, buf_fn)):
            s, e = int(ptr[gi]), int(ptr[gi + 1]) - 1  # strip virtual node
            h = rep[s:e]
            assert h.shape[0] == g_raw.x.shape[0], f"Node count drift in {fn}: {h.shape[0]} vs {g_raw.x.shape[0]}"
            out.append((g_raw, h, fn))
        del batch, rep

    for fp in pt_files:
        g = torch.load(fp, map_location="cpu", weights_only=False)
        gt = prep_graph(g, tfm)
        gn = gt.x.shape[0]
        if buf_tfm and (buf_n + gn > MAX_NODES_PER_BATCH):
            flush()
            buf_raw, buf_tfm, buf_fn, buf_n = [], [], [], 0
        buf_raw.append(g); buf_tfm.append(gt); buf_fn.append(os.path.basename(fp)); buf_n += gn
    flush()
    return out


@torch.no_grad()
def embed_graphs_roi_level(model, pt_paths, tfm):
    """Exact option1_bracs.py ROI pooling (global_mean_pool including VN)."""
    embs = []
    buf_tfm, buf_n = [], 0

    def flush():
        if not buf_tfm:
            return
        batch = Batch.from_data_list(buf_tfm).to(DEVICE)
        h = model.embed(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        h = global_mean_pool(h, batch.batch).cpu().numpy().astype(np.float32)
        embs.append(h)
        del batch, h

    for fp in pt_paths:
        g = torch.load(fp, map_location="cpu", weights_only=False)
        gt = prep_graph(g, tfm)
        gn = gt.x.shape[0]
        if buf_tfm and (buf_n + gn > MAX_NODES_PER_BATCH):
            flush()
            buf_tfm, buf_n = [], 0
        buf_tfm.append(gt); buf_n += gn
    flush()
    return np.vstack(embs)


# ==================== PART 1: PANNUKE STRUCTURAL PROBES ====================

def build_probe_fold(embedded_graphs):
    """Exact phase0_probe_v2.py graph targets + mean_dist, clustering, node mean_cn, pairwise CN."""
    rng = np.random.default_rng(SEED)
    graphs = []
    for g, h, fn in embedded_graphs:
        x = g.x.numpy().astype(np.float32)
        lbl = g.labels.numpy().reshape(-1).astype(np.int64)
        n = x.shape[0]
        ei = g.edge_index.numpy()
        ea = g.edge_attr.numpy().reshape(-1).astype(np.float32) if getattr(g, "edge_attr", None) is not None else None

        A = np.zeros((n, n), dtype=np.int32)
        D = np.zeros((n, n), dtype=np.float32)
        Dc = np.zeros((n, n), dtype=np.int32)
        if ei.shape[1] > 0:
            mask = ei[0] != ei[1]
            u_e, v_e = ei[0][mask], ei[1][mask]
            A[u_e, v_e] = 1
            A = ((A + A.T) > 0).astype(np.int32)
            if ea is not None:
                d_e = ea[mask]
                np.add.at(D, (u_e, v_e), d_e); np.add.at(Dc, (u_e, v_e), 1)
                np.add.at(D, (v_e, u_e), d_e); np.add.at(Dc, (v_e, u_e), 1)
        D = np.where(Dc > 0, D / np.maximum(Dc, 1), 0.0)

        deg = A.sum(axis=1).astype(np.float32)
        mean_dist = np.where(deg > 0, D.sum(axis=1) / np.maximum(deg, 1.0), np.nan).astype(np.float32)
        A2 = A @ A
        two_tri = (A2 * A).sum(axis=1).astype(np.float32)
        wedges = deg * (deg - 1.0)
        clust_deg2 = np.where(wedges > 0, two_tri / np.maximum(wedges, 1.0), np.nan).astype(np.float32)
        clust_all = np.where(wedges > 0, two_tri / np.maximum(wedges, 1.0), 0.0).astype(np.float32)
        mean_cn = np.where(deg > 0, two_tri / np.maximum(deg, 1.0), np.nan).astype(np.float32)

        iu, iv = np.triu_indices(n, k=1)
        is_edge = A[iu, iv] == 1
        p_u, p_v = iu[is_edge], iv[is_edge]
        m = len(p_u)

        pos = np.empty((0, 2), dtype=np.int64)
        rneg = np.empty((0, 2), dtype=np.int64)
        h2neg = np.empty((0, 2), dtype=np.int64)
        pos_cn = np.empty((0,), dtype=np.float32)
        rneg_cn = np.empty((0,), dtype=np.float32)
        h2neg_cn = np.empty((0,), dtype=np.float32)

        if m > 0:
            pos = np.stack([p_u, p_v], axis=1).astype(np.int64)
            pos_cn = A2[p_u, p_v].astype(np.float32)

            non_edge = ~is_edge
            nu, nv = iu[non_edge], iv[non_edge]
            if len(nu) > 0:
                k = min(m, len(nu))
                idx = rng.choice(len(nu), size=k, replace=False)
                rneg = np.stack([nu[idx], nv[idx]], axis=1).astype(np.int64)
                rneg_cn = A2[nu[idx], nv[idx]].astype(np.float32)

            is_2hop = non_edge & (A2[iu, iv] > 0)
            h2u, h2v = iu[is_2hop], iv[is_2hop]
            if len(h2u) > 0:
                k2 = min(m, len(h2u))
                idx2 = rng.choice(len(h2u), size=k2, replace=False)
                h2neg = np.stack([h2u[idx2], h2v[idx2]], axis=1).astype(np.int64)
                h2neg_cn = A2[h2u[idx2], h2v[idx2]].astype(np.float32)

        graphs.append({
            "fn": fn, "X": x, "H": h, "y": lbl,
            "deg": deg, "mean_dist": mean_dist,
            "clust_deg2": clust_deg2, "clust_all": clust_all, "mean_cn": mean_cn,
            "pos": pos, "rand_neg": rneg, "hop2_neg": h2neg,
            "pos_cn": pos_cn, "rand_neg_cn": rneg_cn, "hop2_neg_cn": h2neg_cn,
        })
    return graphs


def assemble(graphs):
    keys_cat = ["deg", "mean_dist", "clust_deg2", "clust_all", "mean_cn"]
    out = {k: [] for k in ["X", "H", "pos", "rand_neg", "hop2_neg", "pos_cn", "rand_neg_cn", "hop2_neg_cn"] + keys_cat}
    off = 0
    for g in graphs:
        out["X"].append(g["X"]); out["H"].append(g["H"])
        for k in keys_cat:
            out[k].append(g[k])
        if len(g["pos"]): out["pos"].append(g["pos"] + off); out["pos_cn"].append(g["pos_cn"])
        if len(g["rand_neg"]): out["rand_neg"].append(g["rand_neg"] + off); out["rand_neg_cn"].append(g["rand_neg_cn"])
        if len(g["hop2_neg"]): out["hop2_neg"].append(g["hop2_neg"] + off); out["hop2_neg_cn"].append(g["hop2_neg_cn"])
        off += len(g["deg"])
    return {
        "X": np.vstack(out["X"]), "H": np.vstack(out["H"]),
        **{k: np.concatenate(out[k]) for k in keys_cat + ["pos_cn", "rand_neg_cn", "hop2_neg_cn"]},
        **{k: np.vstack(out[k]) for k in ["pos", "rand_neg", "hop2_neg"]},
    }


class MLP2(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


def cosine_auc(Z, pos, neg):
    Zt = F.normalize(torch.from_numpy(Z).to(DEVICE), dim=1, eps=1e-8)
    pairs = torch.from_numpy(np.vstack([pos, neg])).to(DEVICE)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), 16384):
            p = pairs[i:i + 16384]
            scores.append((Zt[p[:, 0]] * Zt[p[:, 1]]).sum(dim=1).cpu().numpy())
    del Zt, pairs
    return float(roc_auc_score(y, np.concatenate(scores)))


def train_reg_es(Z_tr, Y_tr, Z_va, Y_va, Z_te, Y_te, max_epochs=40, patience=6, bs=2048, lr=1e-3):
    if Y_tr.ndim == 1:
        m_tr, m_va, m_te = ~np.isnan(Y_tr), ~np.isnan(Y_va), ~np.isnan(Y_te)
        Z_tr, Y_tr = Z_tr[m_tr], Y_tr[m_tr]
        Z_va, Y_va = Z_va[m_va], Y_va[m_va]
        Z_te, Y_te = Z_te[m_te], Y_te[m_te]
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
    best_val, best_sd, no_imp = -1e9, None, 0

    def eval_r2(Zt, Y_np):
        model.eval()
        with torch.no_grad():
            p = torch.cat([model(Zt[i:i + 4096]) for i in range(0, len(Zt), 4096)]).cpu().numpy()
        return float(r2_score(Y_np, p.ravel() if out_dim == 1 else p, multioutput="uniform_average"))

    for _ in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); loss_fn(model(Ztr[idx]), Ytr[idx]).backward(); opt.step()
        val_r2 = eval_r2(Zva, Y_va)
        if val_r2 > best_val + 1e-4:
            best_val, best_sd, no_imp = val_r2, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_sd)
    te_r2 = eval_r2(Zte, Y_te)
    del Ztr, Ytr, Zva, Zte, model
    return te_r2


def train_pair_reg_es(Z_tr, p_tr, y_tr, Z_va, p_va, y_va, Z_te, p_te, y_te, max_epochs=40, patience=6, bs=2048, lr=1e-3):
    """Pairwise regression (e.g. log1p(Common Neighbors)) with exact pair MLP [hu*hv, |hu-hv|]."""
    set_seed(SEED)
    Ztr, Zva, Zte = torch.from_numpy(Z_tr).to(DEVICE), torch.from_numpy(Z_va).to(DEVICE), torch.from_numpy(Z_te).to(DEVICE)
    ptr, pva, pte = torch.from_numpy(p_tr).to(DEVICE), torch.from_numpy(p_va).to(DEVICE), torch.from_numpy(p_te).to(DEVICE)
    ytr = torch.from_numpy(y_tr.astype(np.float32)).to(DEVICE).unsqueeze(1)

    model = MLP2(Ztr.size(1) * 2, 1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    m = ptr.size(0)
    best_val, best_sd, no_imp = -1e9, None, 0

    def pf(Zt, p):
        hu, hv = Zt[p[:, 0]], Zt[p[:, 1]]
        return torch.cat([hu * hv, torch.abs(hu - hv)], dim=1)

    def eval_r2(Zt, p_t, y_np):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(p_t), 4096):
                preds.append(model(pf(Zt, p_t[i:i + 4096])).cpu().numpy().ravel())
        return float(r2_score(y_np, np.concatenate(preds)))

    for _ in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(m, device=DEVICE)
        for i in range(0, m, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); loss_fn(model(pf(Ztr, ptr[idx])), ytr[idx]).backward(); opt.step()
        val_r2 = eval_r2(Zva, pva, y_va)
        if val_r2 > best_val + 1e-4:
            best_val, best_sd, no_imp = val_r2, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_sd)
    te_r2 = eval_r2(Zte, pte, y_te)
    del Ztr, Zva, Zte, ptr, pva, pte, ytr, model
    return te_r2


def train_edge_es(Z_tr, pos_tr, neg_tr, Z_va, pos_va, neg_va, Z_te, pos_te, neg_te, extra_neg_te=None, max_epochs=40, patience=6, bs=2048, lr=1e-3):
    set_seed(SEED)
    Ztr, Zva, Zte = torch.from_numpy(Z_tr).to(DEVICE), torch.from_numpy(Z_va).to(DEVICE), torch.from_numpy(Z_te).to(DEVICE)
    ptr = torch.from_numpy(np.vstack([pos_tr, neg_tr])).to(DEVICE)
    ytr = torch.from_numpy(np.concatenate([np.ones(len(pos_tr), dtype=np.float32), np.zeros(len(neg_tr), dtype=np.float32)])).to(DEVICE).unsqueeze(1)
    pva = torch.from_numpy(np.vstack([pos_va, neg_va])).to(DEVICE)
    yva = np.concatenate([np.ones(len(pos_va)), np.zeros(len(neg_va))])
    pte = torch.from_numpy(np.vstack([pos_te, neg_te])).to(DEVICE)
    yte = np.concatenate([np.ones(len(pos_te)), np.zeros(len(neg_te))])

    model = MLP2(Ztr.size(1) * 2, 1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    m = ptr.size(0)
    best_val, best_sd, no_imp = -1e9, None, 0

    def pf(Zt, p):
        hu, hv = Zt[p[:, 0]], Zt[p[:, 1]]
        return torch.cat([hu * hv, torch.abs(hu - hv)], dim=1)

    def eval_auc(Zt, p_t, y_np):
        model.eval()
        logits = []
        with torch.no_grad():
            for i in range(0, len(p_t), 4096):
                logits.append(model(pf(Zt, p_t[i:i + 4096])).cpu().numpy().ravel())
        return float(roc_auc_score(y_np, np.concatenate(logits)))

    for _ in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(m, device=DEVICE)
        for i in range(0, m, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); loss_fn(model(pf(Ztr, ptr[idx])), ytr[idx]).backward(); opt.step()
        val_auc = eval_auc(Zva, pva, yva)
        if val_auc > best_val + 1e-4:
            best_val, best_sd, no_imp = val_auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_sd)
    te_auc = eval_auc(Zte, pte, yte)
    extra_auc = None
    if extra_neg_te is not None:
        p_ex = torch.from_numpy(np.vstack([pos_te, extra_neg_te])).to(DEVICE)
        y_ex = np.concatenate([np.ones(len(pos_te)), np.zeros(len(extra_neg_te))])
        extra_auc = eval_auc(Zte, p_ex, y_ex)
        del p_ex
    del Ztr, Zva, Zte, ptr, ytr, pva, pte, model
    return te_auc, extra_auc


def run_structural_probes(fold_graphs, include_x_baselines=False):
    keys = [
        "feat_r2_H", "deg_r2_H", "mean_dist_r2_H",
        "clust_deg2_r2_H", "clust_all_r2_H", "mean_cn_r2_H",
        "cn_pos_log1p_r2_H", "cn_2hop_log1p_r2_H",
        "edge_rand_H", "edge_2hop_H", "edge_rand2hop_H",
        "cos_stdH_rand", "cos_stdH_2hop", "cos_rawH_rand", "cos_rawH_2hop",
    ]
    if include_x_baselines:
        keys += ["deg_r2_X", "mean_dist_r2_X", "clust_deg2_r2_X", "mean_cn_r2_X",
                 "cn_pos_log1p_r2_X", "cn_2hop_log1p_r2_X", "edge_rand_X", "edge_2hop_X"]
    m = {k: [] for k in keys}

    for i in range(3):
        outer_tr = [g for j in range(3) if j != i for g in fold_graphs[j]]
        rng = np.random.default_rng(SEED + i)
        perm = rng.permutation(len(outer_tr))
        n_val = max(1, int(0.10 * len(outer_tr)))
        va = assemble([outer_tr[k] for k in perm[:n_val]])
        tr = assemble([outer_tr[k] for k in perm[n_val:]])
        te = assemble(fold_graphs[i])

        h_mu, h_sd = tr["H"].mean(0), tr["H"].std(0) + 1e-6
        H_tr, H_va, H_te = (tr["H"] - h_mu) / h_sd, (va["H"] - h_mu) / h_sd, (te["H"] - h_mu) / h_sd

        x_mu, x_sd = tr["X"].mean(0), tr["X"].std(0)
        valid = x_sd > 1e-6
        X_tr = (tr["X"][:, valid] - x_mu[valid]) / x_sd[valid]
        X_va = (va["X"][:, valid] - x_mu[valid]) / x_sd[valid]
        X_te = (te["X"][:, valid] - x_mu[valid]) / x_sd[valid]

        m["feat_r2_H"].append(train_reg_es(H_tr, X_tr, H_va, X_va, H_te, X_te))
        m["deg_r2_H"].append(train_reg_es(H_tr, tr["deg"], H_va, va["deg"], H_te, te["deg"]))
        m["mean_dist_r2_H"].append(train_reg_es(H_tr, tr["mean_dist"], H_va, va["mean_dist"], H_te, te["mean_dist"]))
        m["clust_deg2_r2_H"].append(train_reg_es(H_tr, tr["clust_deg2"], H_va, va["clust_deg2"], H_te, te["clust_deg2"]))
        m["clust_all_r2_H"].append(train_reg_es(H_tr, tr["clust_all"], H_va, va["clust_all"], H_te, te["clust_all"]))
        m["mean_cn_r2_H"].append(train_reg_es(H_tr, tr["mean_cn"], H_va, va["mean_cn"], H_te, te["mean_cn"]))

        m["cn_pos_log1p_r2_H"].append(train_pair_reg_es(
            H_tr, tr["pos"], np.log1p(tr["pos_cn"]),
            H_va, va["pos"], np.log1p(va["pos_cn"]),
            H_te, te["pos"], np.log1p(te["pos_cn"]),
        ))
        m["cn_2hop_log1p_r2_H"].append(train_pair_reg_es(
            H_tr, tr["hop2_neg"], np.log1p(tr["hop2_neg_cn"]),
            H_va, va["hop2_neg"], np.log1p(va["hop2_neg_cn"]),
            H_te, te["hop2_neg"], np.log1p(te["hop2_neg_cn"]),
        ))

        er_te, er_2h = train_edge_es(H_tr, tr["pos"], tr["rand_neg"], H_va, va["pos"], va["rand_neg"],
                                     H_te, te["pos"], te["rand_neg"], extra_neg_te=te["hop2_neg"])
        e2_te, _ = train_edge_es(H_tr, tr["pos"], tr["hop2_neg"], H_va, va["pos"], va["hop2_neg"],
                                 H_te, te["pos"], te["hop2_neg"])
        m["edge_rand_H"].append(er_te); m["edge_rand2hop_H"].append(er_2h); m["edge_2hop_H"].append(e2_te)
        m["cos_stdH_rand"].append(cosine_auc(H_te, te["pos"], te["rand_neg"]))
        m["cos_stdH_2hop"].append(cosine_auc(H_te, te["pos"], te["hop2_neg"]))
        m["cos_rawH_rand"].append(cosine_auc(te["H"], te["pos"], te["rand_neg"]))
        m["cos_rawH_2hop"].append(cosine_auc(te["H"], te["pos"], te["hop2_neg"]))

        if include_x_baselines:
            m["deg_r2_X"].append(train_reg_es(X_tr, tr["deg"], X_va, va["deg"], X_te, te["deg"]))
            m["mean_dist_r2_X"].append(train_reg_es(X_tr, tr["mean_dist"], X_va, va["mean_dist"], X_te, te["mean_dist"]))
            m["clust_deg2_r2_X"].append(train_reg_es(X_tr, tr["clust_deg2"], X_va, va["clust_deg2"], X_te, te["clust_deg2"]))
            m["mean_cn_r2_X"].append(train_reg_es(X_tr, tr["mean_cn"], X_va, va["mean_cn"], X_te, te["mean_cn"]))
            m["cn_pos_log1p_r2_X"].append(train_pair_reg_es(
                X_tr, tr["pos"], np.log1p(tr["pos_cn"]), X_va, va["pos"], np.log1p(va["pos_cn"]), X_te, te["pos"], np.log1p(te["pos_cn"])))
            m["cn_2hop_log1p_r2_X"].append(train_pair_reg_es(
                X_tr, tr["hop2_neg"], np.log1p(tr["hop2_neg_cn"]), X_va, va["hop2_neg"], np.log1p(va["hop2_neg_cn"]), X_te, te["hop2_neg"], np.log1p(te["hop2_neg_cn"])))
            m["edge_rand_X"].append(train_edge_es(X_tr, tr["pos"], tr["rand_neg"], X_va, va["pos"], va["rand_neg"], X_te, te["pos"], te["rand_neg"])[0])
            m["edge_2hop_X"].append(train_edge_es(X_tr, tr["pos"], tr["hop2_neg"], X_va, va["pos"], va["hop2_neg"], X_te, te["pos"], te["hop2_neg"])[0])

        print(f"  [Probes Fold {i+1}] FeatR2={m['feat_r2_H'][-1]:.4f} | DegR2={m['deg_r2_H'][-1]:.4f} | "
              f"MD={m['mean_dist_r2_H'][-1]:.4f} | Clust={m['clust_deg2_r2_H'][-1]:.4f} | "
              f"CN(node/pos/2h)={m['mean_cn_r2_H'][-1]:.4f}/{m['cn_pos_log1p_r2_H'][-1]:.4f}/{m['cn_2hop_log1p_r2_H'][-1]:.4f} | "
              f"Edge(Rand/2h)={m['edge_rand_H'][-1]:.4f}/{m['edge_2hop_H'][-1]:.4f}")

    return {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "folds": [round(float(x), 4) for x in v]} for k, v in m.items()}


# ==================== PART 2: DOWNSTREAM MACRO F1 ====================

def eval_logreg_folds(H_folds, y_folds):
    f1s, f1s_4cls, bals, accs = [], [], [], []
    for i in range(len(H_folds)):
        H_tr = np.vstack([H_folds[j] for j in range(len(H_folds)) if j != i])
        y_tr = np.concatenate([y_folds[j] for j in range(len(H_folds)) if j != i])
        H_te, y_te = H_folds[i], y_folds[i]
        clf = Pipeline([
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000, class_weight="balanced", random_state=SEED)),
        ])
        clf.fit(H_tr, y_tr)
        pred = clf.predict(H_te)
        f1s.append(f1_score(y_te, pred, average="macro") * 100.0)
        # 4-class F1 excluding PanNuke Dead class (label 3)
        per_cls = f1_score(y_te, pred, labels=[0, 1, 2, 4], average=None, zero_division=0) * 100.0
        f1s_4cls.append(float(per_cls.mean()))
        bals.append(balanced_accuracy_score(y_te, pred) * 100.0)
        accs.append(accuracy_score(y_te, pred) * 100.0)
    return {
        "macro_f1": round(float(np.mean(f1s)), 2), "macro_f1_std": round(float(np.std(f1s)), 2),
        "macro_f1_4cls_no_dead": round(float(np.mean(f1s_4cls)), 2),
        "bal_acc": round(float(np.mean(bals)), 2), "acc": round(float(np.mean(accs)), 2),
        "folds": [round(float(x), 4) for x in f1s],
    }


def eval_pannuke_f1(fold_graphs):
    H_pan = [np.vstack([g["H"] for g in fg]) for fg in fold_graphs]
    y_pan = [np.concatenate([g["y"] for g in fg]) for fg in fold_graphs]
    res_pan = eval_logreg_folds(H_pan, y_pan)

    H_br, y_br = [], []
    for fg in fold_graphs:
        br = [g for g in fg if "breast" in g["fn"].lower()]
        H_br.append(np.vstack([g["H"] for g in br]))
        y_br.append(np.concatenate([g["y"] for g in br]))
    res_br = eval_logreg_folds(H_br, y_br)
    return {"pan": res_pan, "breast": res_br}


def eval_nucls_f1(model, tfm):
    pt_files = sorted(glob.glob(os.path.join(NUCLS_PT_DIR, "*.pt")))
    if not pt_files:
        return {"status": "skipped_missing_data"}
    emb_list = embed_graphs_node_level(model, pt_files, tfm)
    H = np.vstack([h for _, h, _ in emb_list])
    y = np.concatenate([g.labels.numpy().reshape(-1).astype(np.int64) for g, _, _ in emb_list])
    slides = np.concatenate([[os.path.splitext(fn)[0].split("_id-")[0]] * g.x.shape[0] for g, _, fn in emb_list])
    classes = sorted(np.unique(y).tolist())

    csv_tr = sorted(glob.glob(os.path.join(NUCLS_SPLIT_DIR, "fold_*_train.csv")))
    if csv_tr:
        splits = []
        for i in range(1, len(csv_tr) + 1):
            tr_s = set(pd.read_csv(os.path.join(NUCLS_SPLIT_DIR, f"fold_{i}_train.csv"))["slide_name"].tolist())
            te_s = set(pd.read_csv(os.path.join(NUCLS_SPLIT_DIR, f"fold_{i}_test.csv"))["slide_name"].tolist())
            splits.append((np.flatnonzero(np.isin(slides, list(tr_s))), np.flatnonzero(np.isin(slides, list(te_s)))))
        mode = f"official_{len(splits)}fold_csv"
    else:
        splits = list(StratifiedGroupKFold(n_splits=5).split(H, y, slides))
        mode = "5fold_slide_grouped_cv"

    f1s, bals, accs = [], [], []
    for tr_i, te_i in splits:
        clf = Pipeline([
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000, class_weight="balanced", random_state=SEED)),
        ])
        clf.fit(H[tr_i], y[tr_i])
        p = clf.predict(H[te_i])
        f1s.append(f1_score(y[te_i], p, labels=classes, average="macro", zero_division=0) * 100.0)
        bals.append(balanced_accuracy_score(y[te_i], p) * 100.0)
        accs.append(accuracy_score(y[te_i], p) * 100.0)
    return {
        "split_mode": mode, "num_cells": int(len(y)),
        "macro_f1": round(float(np.mean(f1s)), 2), "macro_f1_std": round(float(np.std(f1s)), 2),
        "bal_acc": round(float(np.mean(bals)), 2), "acc": round(float(np.mean(accs)), 2),
        "folds": [round(float(x), 4) for x in f1s],
    }


def eval_bracs_f1(model, tfm):
    if not os.path.exists(BRACS_META_CSV):
        return {"status": "skipped_missing_data"}
    df = pd.read_csv(BRACS_META_CSV).reset_index(drop=True)
    pt_paths = []
    for _, r in df.iterrows():
        p1 = os.path.join(BRACS_DATA_ROOT, r["graph_path"])
        p2 = os.path.join("./data/graph-bracs/data", f"{r['sample_id']}.pt")
        pt_paths.append(p1 if os.path.exists(p1) else p2)

    H_all = embed_graphs_roi_level(model, pt_paths, tfm)
    y_all = LabelEncoder().fit_transform(df["label"].values)
    wsi_all = df["sample_id"].apply(lambda s: "_".join(s.split("_")[:2])).values

    def run_splits(H, y, splits):
        f1s, accs = [], []
        for tr_i, va_i in splits:
            clf = Pipeline([
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(solver="lbfgs", max_iter=2500, class_weight="balanced", random_state=SEED)),
            ])
            clf.fit(H[tr_i], y[tr_i])
            p = clf.predict(H[va_i])
            f1s.append(f1_score(y[va_i], p, average="macro") * 100.0)
            accs.append(accuracy_score(y[va_i], p) * 100.0)
        return {
            "macro_f1": round(float(np.mean(f1s)), 2), "macro_f1_std": round(float(np.std(f1s)), 2),
            "acc": round(float(np.mean(accs)), 2), "folds": [round(float(x), 4) for x in f1s],
        }

    # Primary: zero-leakage 5-fold WSI-grouped CV over all 4,493 ROIs
    sgkf_all = list(StratifiedGroupKFold(n_splits=5).split(H_all, y_all, wsi_all))
    res_wsi_all = run_splits(H_all, y_all, sgkf_all)

    # Exact option1_bracs.py parity: train-only WSI-grouped CV + official (98.4% leaked) 899-ROI test split
    tr_m = (df["split"] == "train").values
    te_m = (df["split"] == "test").values
    sgkf_tr = list(StratifiedGroupKFold(n_splits=5).split(H_all[tr_m], y_all[tr_m], wsi_all[tr_m]))
    res_wsi_tr = run_splits(H_all[tr_m], y_all[tr_m], sgkf_tr)

    clf = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(solver="lbfgs", max_iter=2500, class_weight="balanced", random_state=SEED)),
    ])
    clf.fit(H_all[tr_m], y_all[tr_m])
    p_te = clf.predict(H_all[te_m])
    res_te = {
        "macro_f1": round(float(f1_score(y_all[te_m], p_te, average="macro") * 100.0), 2),
        "acc": round(float(accuracy_score(y_all[te_m], p_te) * 100.0), 2),
    }
    return {"wsi_cv_all": res_wsi_all, "wsi_cv_train": res_wsi_tr, "official_test_leaked": res_te}


def main():
    p = argparse.ArgumentParser(description="Unified GrapHist checkpoint evaluation suite (probes + 3 benchmarks)")
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pt")
    p.add_argument("--out", type=str, required=True, help="Output JSON path")
    p.add_argument("--fast", action="store_true", help="PanNuke probes + PanNuke F1 only (Kaggle sanity mode)")
    p.add_argument("--include_x_baselines", action="store_true", help="Also run Raw X structural probes")
    args = p.parse_args()

    t0 = time.time()
    with open(NORM_JSON) as f:
        scale_vals = json.load(f)
    tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])

    print(f"=== Loading checkpoint: {args.ckpt} on {DEVICE} ===")
    model = load_model(args.ckpt)

    print("1/4 Embedding PanNuke 40x folds...")
    fold_graphs = []
    for fold in FOLDS:
        pts = sorted(glob.glob(os.path.join(PANNUKE_ROOT, fold, "*.pt")))
        assert pts, f"No PanNuke .pt files in {os.path.join(PANNUKE_ROOT, fold)}"
        emb_list = embed_graphs_node_level(model, pts, tfm)
        fold_graphs.append(build_probe_fold(emb_list))
        print(f"  {fold}: {len(pts)} graphs embedded")

    print("2/4 Running PanNuke 3-fold val-selected structural probes...")
    probes = run_structural_probes(fold_graphs, include_x_baselines=args.include_x_baselines)

    print("3/4 Running PanNuke 40x downstream Macro F1 (Pan & Breast)...")
    pannuke_f1 = eval_pannuke_f1(fold_graphs)
    print(f"  PanNuke Pan   : {pannuke_f1['pan']['macro_f1']:.2f} ± {pannuke_f1['pan']['macro_f1_std']:.2f}%")
    print(f"  PanNuke Breast: {pannuke_f1['breast']['macro_f1']:.2f} ± {pannuke_f1['breast']['macro_f1_std']:.2f}% "
          f"(4-cls no Dead: {pannuke_f1['breast']['macro_f1_4cls_no_dead']:.2f}%)")

    nucls_f1 = {"status": "skipped_fast_mode"}
    bracs_f1 = {"status": "skipped_fast_mode"}
    if not args.fast:
        print("4/4 Running NuCLS & BRACS downstream Macro F1...")
        nucls_f1 = eval_nucls_f1(model, tfm)
        if "macro_f1" in nucls_f1:
            print(f"  NuCLS ({nucls_f1['split_mode']}): {nucls_f1['macro_f1']:.2f} ± {nucls_f1['macro_f1_std']:.2f}%")
        bracs_f1 = eval_bracs_f1(model, tfm)
        if "wsi_cv_all" in bracs_f1:
            print(f"  BRACS WSI-CV (all 4,493): {bracs_f1['wsi_cv_all']['macro_f1']:.2f} ± {bracs_f1['wsi_cv_all']['macro_f1_std']:.2f}% | "
                  f"WSI-CV (train): {bracs_f1['wsi_cv_train']['macro_f1']:.2f}% | Official test (leaked): {bracs_f1['official_test_leaked']['macro_f1']:.2f}%")

    payload = {
        "ckpt": args.ckpt,
        "elapsed_sec": round(time.time() - t0, 1),
        "fast_mode": args.fast,
        "probes": probes,
        "downstream": {"pannuke": pannuke_f1, "nucls": nucls_f1, "bracs": bracs_f1},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved evaluation report -> {args.out} ({payload['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
