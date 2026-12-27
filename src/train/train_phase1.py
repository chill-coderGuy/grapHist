import argparse, glob, json, os, random, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose, ToUndirected

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import build_model
from utils import AddVirtualNode, NormalizeData, set_random_seed

def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"

class PackedTCGADataset(Dataset):
    def __init__(self, shard_glob: str, norm_json: str, max_graphs: int = 0):
        self.shards, self.index, self.shard_names = [], [], []
        self.dropped_nonfinite = 0
        for s_idx, p in enumerate(sorted(glob.glob(shard_glob))):
            d = torch.load(p, map_location="cpu", weights_only=False)
            self.shards.append(d)
            self.shard_names.append(os.path.basename(p))
            x, ea, nptr, eptr, ng = d["x"], d["edge_attr"], d["node_ptr"], d["edge_ptr"], d["num_graphs"]
            bad_g = set()
            x_bad = torch.nonzero(~torch.isfinite(x).all(dim=1), as_tuple=True)[0]
            if x_bad.numel():
                bad_g.update(torch.bucketize(x_bad, nptr[1:], right=True).tolist())
            ea_mask = ~torch.isfinite(ea).all(dim=1) if ea.ndim > 1 else ~torch.isfinite(ea)
            ea_bad = torch.nonzero(ea_mask, as_tuple=True)[0]
            if ea_bad.numel():
                bad_g.update(torch.bucketize(ea_bad, eptr[1:], right=True).tolist())
            self.dropped_nonfinite += len(bad_g)
            self.index.extend((s_idx, g) for g in range(ng) if g not in bad_g)
        assert self.index, f"No clean graphs found matching {shard_glob}"
        print(f"PackedTCGADataset: kept {len(self.index):,} clean graphs (dropped {self.dropped_nonfinite} non-finite graphs)", flush=True)
        if max_graphs and max_graphs > 0:
            self.index = self.index[:max_graphs]
        with open(norm_json, "r") as f:
            scale_vals = json.load(f)
        self.tfm = Compose([ToUndirected(), NormalizeData(scale_vals), AddVirtualNode()])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        s_idx, g_idx = self.index[idx]
        d = self.shards[s_idx]
        n0, n1 = d["node_ptr"][g_idx].item(), d["node_ptr"][g_idx + 1].item()
        e0, e1 = d["edge_ptr"][g_idx].item(), d["edge_ptr"][g_idx + 1].item()
        ea = d["edge_attr"][e0:e1]
        if ea.ndim == 1:
            ea = ea.unsqueeze(-1)
        return self.tfm(Data(x=d["x"][n0:n1], edge_index=d["edge_index"][:, e0:e1], edge_attr=ea))

def build_graphist_model():
    class Args:
        encoder = "acm_gin"; decoder = "acm_gin"; drop_edge_rate = 0.0
        mask_rate = 0.5; replace_rate = 0.1; num_hidden = 512; num_layers = 5
        num_heads = 4; num_out_heads = 1; num_edge_features = 1; residual = None
        attn_drop = 0.1; in_drop = 0.2; norm = None; negative_slope = 0.2
        batchnorm = False; activation = "prelu"; loss_fn = "sce"; alpha_l = 3
        concat_hidden = True; num_features = 96
    return build_model(Args())

def sample_edges(batch, edge_mask_rate: float = 0.0):
    ei, ea, bv, ptr = batch.edge_index, batch.edge_attr, batch.batch, batch.ptr
    num_nodes, dev = batch.x.size(0), ei.device
    is_vn = torch.zeros(num_nodes, dtype=torch.bool, device=dev)
    is_vn[ptr[1:] - 1] = True
    u, v = ei[0], ei[1]
    real_m = (~is_vn[u]) & (~is_vn[v]) & (u != v)
    e_key = torch.minimum(u, v).long() * num_nodes + torch.maximum(u, v).long()
    uniq_keys = torch.unique(e_key[real_m])
    m_u = uniq_keys.numel()
    if m_u == 0:
        empty = torch.empty(0, dtype=torch.long, device=dev)
        return ei, ea, ~is_vn, (empty, empty, empty, empty)
    if edge_mask_rate > 0.0:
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
    if rep_s.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=dev)
        return use_ei, use_ea, ~is_vn, (pu, pv, empty, empty)
    ru = rep_s + torch.minimum((torch.rand(len(rep_s), device=dev) * rep_l).long(), rep_l - 1)
    rv = rep_s + torch.minimum((torch.rand(len(rep_s), device=dev) * rep_l).long(), rep_l - 1)
    diff = ru != rv; ru, rv = ru[diff], rv[diff]
    nk = torch.minimum(ru, rv) * num_nodes + torch.maximum(ru, rv)
    nk = torch.unique(nk[~torch.isin(nk, uniq_keys)])
    k = min(nk.numel(), target_keys.numel())
    nk = nk[torch.randperm(nk.numel(), device=dev)[:k]]
    return use_ei, use_ea, ~is_vn, (pu, pv, nk // num_nodes, nk % num_nodes)

def validate_resume(ckpt, args, shard_names):
    saved = ckpt["args"]
    fields = ("arm", "objective", "seed", "epochs", "batch_size", "lr", "head_lr",
              "weight_decay", "w_edge", "edge_mask_rate", "grad_clip", "amp",
              "max_graphs", "shard_glob", "norm_json", "init_ckpt")
    mismatches = [key for key in fields if saved.get(key) != getattr(args, key)]
    if ckpt["shards"] != shard_names:
        mismatches.append("shards")
    if ckpt["scheduler_state_dict"]["T_max"] != args.epochs:
        mismatches.append("T_max")
    if args.objective == "sce_adj" and ckpt.get("struct_head_state_dict") is None:
        mismatches.append("struct_head_state_dict")
    if args.amp and not ckpt.get("scaler_state_dict"):
        mismatches.append("scaler_state_dict")
    if mismatches:
        raise ValueError("Incompatible resume checkpoint: " + ", ".join(mismatches))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=str, default="E4")
    p.add_argument("--arm", type=str, choices=["armA", "armB"], required=True)
    p.add_argument("--objective", type=str, choices=["sce", "sce_adj"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_ckpt", type=str, default="./checkpoints/graphist.pt")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--shard_glob", type=str, default="data/tcga_packed/*_train.pt")
    p.add_argument("--norm_json", type=str, default="data/tcga/normalization.json")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head_lr", type=float, default=1e-2)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--w_edge", type=float, default=3.0)
    p.add_argument("--edge_mask_rate", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=2.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--max_graphs", type=int, default=0)
    p.add_argument("--save_dir", type=str, default="/kaggle/working/outputs")
    p.add_argument("--no_save_final", action="store_true")
    p.add_argument("--stop_after_epochs", type=int, default=0,
                   help="Pause after this many total epochs, keeping --epochs as the cosine horizon")
    args = p.parse_args()
    if args.stop_after_epochs and (args.no_save_final or not 0 < args.stop_after_epochs < args.epochs):
        p.error("--stop_after_epochs requires checkpoint saving and a value between 1 and epochs-1")

    assert (args.arm == "armA" and args.objective == "sce") or (args.arm == "armB" and args.objective == "sce_adj")
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"{args.exp}_{args.arm}_seed{args.seed}"

    ds = PackedTCGADataset(args.shard_glob, args.norm_json, args.max_graphs)
    model = build_graphist_model().to(device)
    edge_scale = nn.Parameter(torch.tensor(2.0, device=device))
    edge_bias = nn.Parameter(torch.tensor(0.0, device=device))

    param_groups = [{"params": list(model.parameters()), "lr": args.lr}]
    all_params = list(model.parameters())
    if args.objective == "sce_adj":
        param_groups.append({"params": [edge_scale, edge_bias], "lr": args.head_lr})
        all_params = all_params + [edge_scale, edge_bias]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    start_epoch, global_step, history = 0, 0, []

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        validate_resume(ckpt, args, ds.shard_names)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        sh = ckpt.get("struct_head_state_dict")
        if sh is not None:
            with torch.no_grad():
                edge_scale.copy_(sh["edge_scale"].to(device))
                edge_bias.copy_(sh["edge_bias"].to(device))
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        assert scheduler.T_max == args.epochs, f"Resume --epochs ({args.epochs}) != saved T_max ({scheduler.T_max})"
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch, global_step, history = ckpt["epoch"] + 1, ckpt["global_step"], ckpt.get("history", [])
        rng = ckpt["rng_states"]
        random.setstate(rng["python"]); np.random.set_state(rng["numpy"]); torch.set_rng_state(rng["torch_cpu"])
        if torch.cuda.is_available() and rng["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["torch_cuda"])
        print(f"Resumed {run_tag} from epoch {start_epoch} (step {global_step})", flush=True)
    else:
        init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        print(f"Initialized {run_tag} from {args.init_ckpt} ({len(ds):,} graphs)", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_total = time.time()

    # GradScaler only calls non-fused AdamW.step when gradients are finite.
    # Older histories cannot establish how many past attempts were skipped.
    successful = 0

    def count_update(opt, positional, keywords):
        nonlocal successful
        successful += 1

    optimizer.register_step_post_hook(count_update)
    for epoch in range(start_epoch, args.epochs):
        before_epoch = successful
        g_gen = torch.Generator(); g_gen.manual_seed(args.seed * 10000 + epoch)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, generator=g_gen, num_workers=0, pin_memory=True)
        model.train(); t_ep = time.time()
        sce_sum, adj_sum, margin_sum, steps_ep = 0.0, 0.0, 0.0, 0

        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp):
                loss_sce = model(batch)
            assert torch.isfinite(loss_sce), f"Non-finite SCE at ep {epoch} step {global_step}"
            scaler.scale(loss_sce).backward()

            loss_adj_val, margin_val = 0.0, 0.0
            if args.objective == "sce_adj":
                use_ei, use_ea, real_m, (pu, pv, nu, nv) = sample_edges(batch, args.edge_mask_rate)
                if pu.numel() > 0 and nu.numel() > 0:
                    with torch.amp.autocast("cuda", enabled=args.amp):
                        rep = model.embed(batch.x, use_ei, use_ea, batch.batch)
                    rep_f = rep.float()
                    z = F.normalize(rep_f - rep_f[real_m].mean(0, keepdim=True), p=2, dim=-1, eps=1e-8)
                    pc, nc = (z[pu] * z[pv]).sum(-1), (z[nu] * z[nv]).sum(-1)
                    logits = edge_scale * torch.cat([pc, nc]) + edge_bias
                    y = torch.cat([torch.ones_like(pc), torch.zeros_like(nc)])
                    loss_adj = F.binary_cross_entropy_with_logits(logits, y)
                    assert torch.isfinite(loss_adj), f"Non-finite Adj BCE at ep {epoch} step {global_step}"
                    scaler.scale(args.w_edge * loss_adj).backward()
                    loss_adj_val, margin_val = float(loss_adj.item()), float((pc.mean() - nc.mean()).item())

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
            scaler.step(optimizer); scaler.update()
            sce_sum += float(loss_sce.item()); adj_sum += loss_adj_val; margin_sum += margin_val
            steps_ep += 1; global_step += 1

        scheduler.step()
        applied = successful - before_epoch
        ep_sec = time.time() - t_ep
        peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
        rec = {
            "updates_attempted": steps_ep, "updates_successful": applied,
            "updates_amp_skipped": steps_ep - applied,
            "epoch": epoch, "global_step": global_step, "lr": optimizer.param_groups[0]["lr"],
            "sce_loss": round(sce_sum / max(steps_ep, 1), 6), "adj_bce": round(adj_sum / max(steps_ep, 1), 6),
            "cos_margin": round(margin_sum / max(steps_ep, 1), 6),
            "edge_scale": round(float(edge_scale.item()), 4) if args.objective == "sce_adj" else None,
            "edge_bias": round(float(edge_bias.item()), 4) if args.objective == "sce_adj" else None,
            "sec": round(ep_sec, 2), "graphs_per_sec": round(len(ds) / max(ep_sec, 1e-6), 1),
            "peak_vram_gb": round(peak_gb, 2),
        }
        history.append(rec)
        print(f"[{run_tag}] ep {epoch:02d}/{args.epochs-1:02d} | sce={rec['sce_loss']:.4f} | adj={rec['adj_bce']:.4f} | "
              f"updates={applied}/{steps_ep} amp_skips={steps_ep - applied} | "
              f"margin={rec['cos_margin']:+.4f} | s/b={rec['edge_scale']}/{rec['edge_bias']} | lr={rec['lr']:.2e} | "
              f"{rec['sec']:.1f}s ({rec['graphs_per_sec']:.0f} g/s) | VRAM={rec['peak_vram_gb']:.2f}GB", flush=True)

        if not args.no_save_final:
            sh_sd = {"edge_scale": edge_scale.detach().cpu(), "edge_bias": edge_bias.detach().cpu()} if args.objective == "sce_adj" else None
            rng_st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state(),
                      "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
            torch.save({"model_state_dict": model.state_dict(), "struct_head_state_dict": sh_sd,
                        "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict(), "epoch": epoch, "global_step": global_step,
                        "history": history, "args": vars(args), "git_commit": get_git_commit(),
                        "shards": ds.shard_names, "rng_states": rng_st}, save_dir / f"{run_tag}_latest_resume.pt")

        if epoch + 1 == args.stop_after_epochs:
            print(f"Paused after {epoch + 1} epochs with cosine horizon {args.epochs}", flush=True)
            return

    if not args.no_save_final:
        sh_sd = {"edge_scale": edge_scale.detach().cpu(), "edge_bias": edge_bias.detach().cpu()} if args.objective == "sce_adj" else None
        final_p = save_dir / f"{run_tag}.pt"
        torch.save({"model_state_dict": model.state_dict(), "struct_head_state_dict": sh_sd, "args": vars(args),
                    "git_commit": get_git_commit(), "seed": args.seed, "epoch": args.epochs - 1,
                    "global_step": global_step, "shards": ds.shard_names,
                    "dropped_nonfinite": ds.dropped_nonfinite, "history": history}, final_p)
        log_p = save_dir / f"{run_tag}_log.json"
        with open(log_p, "w") as f:
            json.dump({"run_tag": run_tag, "git_commit": get_git_commit(), "torch_version": torch.__version__,
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                       "total_sec": round(time.time() - t_total, 2), "shards": ds.shard_names,
                       "num_graphs": len(ds), "dropped_nonfinite": ds.dropped_nonfinite,
                       "args": vars(args), "history": history}, f, indent=2)
        print(f"SAVED FINAL CHECKPOINT -> {final_p}\nSAVED LOG -> {log_p}", flush=True)

if __name__ == "__main__":
    main()

# END_OF_TRAIN_PHASE1
