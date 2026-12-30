"""GrapHist E4 v2.1 companion. Run from the repository root with trusted graph assets."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedGroupKFold

from e4_aggregate import EDGES, SECONDARY, F1, read_json, require, validate

HERE = Path(__file__).resolve().parent
ROOT = HERE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def representation(h):
    """Accumulate the centered scatter matrix without creating a second full embedding."""
    gram = np.zeros((h.shape[1], h.shape[1]), dtype=np.float64)
    center = h.mean(axis=0, dtype=np.float64)
    for start in range(0, len(h), 8192):
        block = h[start:start + 8192] - center
        gram += block.T @ block
    eig = np.linalg.eigvalsh(gram).clip(min=0)[::-1]
    require(eig.sum() > 0, "zero embedding variance")
    s = np.sqrt(eig[eig > 0])
    p = s / s.sum()
    return {"effective_rank": float(np.exp(-p @ np.log(p))),
            "pca5_variance": float(eig[:5].sum() / eig.sum())}


def features(data):
    if data is None:
        return {}
    cols = data["columns"]
    require(data["verified"] is True and data["source"].strip() and isinstance(cols, list) and len(cols) == 96,
            "expected verified ordered 96-column mapping with source")
    names = [c["name"] for c in cols]
    require(len(set(names)) == 96 and all(n.strip() and n == n.strip() for n in names), "invalid feature names")
    groups = {}
    for i, c in enumerate(cols):
        group = c["group"]
        require(type(c["index"]) is int and c["index"] == i and group.strip() and group == group.strip(),
                "invalid feature mapping")
        groups.setdefault(group, []).append(i)
    require({"intensity", "morphology", "texture"} <= groups.keys(), "missing required feature groups")
    return groups


def partition(slides, manifest):
    slides = set(slides)
    if manifest is None:
        return {"nucls_unverified": slides}, "Unresolved E4 overlap. Original pretraining overlap unknown."
    ids = manifest["slide_to_wsi"]
    wsis = manifest["retained_training_wsis"]
    require(manifest["verified"] is True and manifest["source"].strip() and manifest["id_namespace"].strip() and
            manifest["complete_after_filter"] is True and set(ids) == slides and
            isinstance(wsis, list) and wsis and len(wsis) == len(set(wsis)), "incomplete WSI manifest")
    require(all(isinstance(w, str) and w and w.strip() == w for w in [*wsis, *ids.values()]),
            "invalid WSI key")
    overlap = {s for s in slides if ids[s] in wsis}
    require(set(wsis) != set((ROOT / "data/tcga/train_wsis.txt").read_text().splitlines()),
            "TCGA training allowlist is not a retained-shard manifest")
    return {"nucls_excluded_overlap": slides - overlap, "nucls_overlap": overlap}, (
        "E4 matching per supplied manifest. Original pretraining exposure unknown.")


def fold_metrics(train, test, raw, groups):
    """Use the selected multi-output MLP's test R² vector, never refit per group."""
    h, x = train["H"], train["X"]
    sd = x.std(0)
    keep = sd > 1e-6
    require(x.shape[1] == 96 and len(raw) == keep.sum(), "feature mask mismatch")
    scale = h.std(0) + 1e-6
    mu = h.mean(0)
    center = x.mean(0)[keep]
    y = (x[:, keep] - center) / sd[keep]
    y_test = (test["X"][:, keep] - center) / sd[keep]
    ridge = Ridge(alpha=10., solver="cholesky").fit((h - mu) / scale, y)
    scores = r2_score(y_test, ridge.predict((test["H"] - mu) / scale), multioutput="raw_values")
    result = {"ridge_r2": float(scores.mean()), **representation(test["H"])}
    for name, idx in groups.items():
        mask = np.isin(np.flatnonzero(keep), idx)
        require(mask.any(), "no variable targets in " + name)
        result["mlp2:" + name] = float(raw[mask].mean())
        result["ridge:" + name] = float(scores[mask].mean())
    return result


def pannuke(ev, folds, groups):
    # Capture the final test call after best-state restoration (eval_suite:260-280).
    # Scope call interception to this single-process companion. No extra MLP fit.
    raw = []
    original = ev.train_reg_es

    def record(*args, **kwargs):
        if args[1].ndim == 1:
            return original(*args, **kwargs)
        last = None

        def score(y, pred, **options):
            nonlocal last
            last = r2_score(y, pred, multioutput="raw_values")
            return r2_score(y, pred, **options)

        with patch.object(ev, "r2_score", score):
            value = original(*args, **kwargs)
        require(last is not None and np.isclose(value, last.mean()), "MLP2 score mismatch")
        raw.append(last)
        return value

    with patch.object(ev, "train_reg_es", record):
        probes = ev.run_structural_probes(folds)
    downstream = ev.eval_pannuke_f1(folds)
    require(len(raw) == 3, "unexpected primary feature call count")
    out = []
    for i, test in enumerate(folds):
        pool = [g for j, fold in enumerate(folds) if i != j for g in fold]
        order = np.random.default_rng(i).permutation(len(pool))
        n = max(1, int(.10 * len(pool)))
        train = [pool[k] for k in order[n:]]
        stack = lambda graphs: {k: np.vstack([g[k] for g in graphs]) for k in ("H", "X")}
        metrics = {k: row["folds"][i] for k, row in probes.items()}
        metrics[F1[0]] = downstream["pan"]["folds"][i]
        metrics.update(fold_metrics(stack(train), stack(test), raw[i], groups))
        names = lambda gs: [g["fn"] for g in gs]
        out.append({"id": fingerprint([ev.FOLDS[i], names(train), names([pool[k] for k in order[:n]]),
                                       names(test)]), "metrics": metrics})
    return out, downstream


def transfer(ev, graphs):
    # Build the same targets and within-patch negatives once. Group both splits by slide.
    slides = np.array([slide(g["fn"]) for g in graphs])
    groups = np.repeat(slides, [len(g["y"]) for g in graphs])
    labels = np.concatenate([g["y"] for g in graphs])
    rows = []
    for i, (_, te_idx) in enumerate(StratifiedGroupKFold(5).split(labels[:, None], labels, groups)):
        te_slides = np.unique(groups[te_idx])
        rest = np.setdiff1d(slides, te_slides)
        order = np.random.default_rng(i).permutation(rest)
        n = max(1, int(.10 * len(order)))
        parts = [order[n:], order[:n], te_slides]
        tr, va, te = [ev.assemble([g for g, s in zip(graphs, slides) if s in subset]) for subset in parts]
        mu, sd = tr["H"].mean(0), tr["H"].std(0) + 1e-6
        a, b, c = [(d["H"] - mu) / sd for d in (tr, va, te)]
        result = {}
        for name in ["deg", "clust_deg2", "mean_cn"]:
            result[name + "_r2_H"] = ev.train_reg_es(a, tr[name], b, va[name], c, te[name])
        result[SECONDARY[2]] = ev.train_pair_reg_es(
            a, tr["hop2_neg"], np.log1p(tr["hop2_neg_cn"]),
            b, va["hop2_neg"], np.log1p(va["hop2_neg_cn"]),
            c, te["hop2_neg"], np.log1p(te["hop2_neg_cn"]))
        for metric, neg in zip(EDGES, ("rand_neg", "hop2_neg")):
            result[metric] = ev.train_edge_es(a, tr["pos"], tr[neg], b, va["pos"], va[neg],
                                              c, te["pos"], te[neg])[0]
        rows.append({"id": fingerprint([s.tolist() for s in parts]), "metrics": result})
    return rows


def slide(fn):
    stem, sep, _ = Path(fn).stem.partition("_id-")
    require(stem and sep, "invalid NuCLS slide name")
    return stem


def load_weights(ev, path, arm, seed):
    import torch
    # Never fall back to pickle. A frozen state-only export also works.
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = ev.build_model(ev.Args())
    model.load_state_dict(obj.get("model_state_dict", obj), strict=True)
    info = {}
    if arm != "frozen":
        require(obj["seed"] == seed and obj["args"]["arm"] == arm, "checkpoint tag mismatch")
        require(obj["args"]["objective"] == ("sce" if arm == "armA" else "sce_adj")
                and obj["args"]["seed"] == seed and obj["args"]["epochs"] == 10,
                "inconsistent E4 objective, seed or horizon")
        history = obj["history"]
        require([r["epoch"] for r in history] == list(range(10)), "incomplete E4 history")
        locked = dict(lr=1e-4, head_lr=1e-2, weight_decay=1e-4, w_edge=3., edge_mask_rate=0.,
                      batch_size=128, epochs=10, grad_clip=2., amp=True, max_graphs=0)
        require(all(obj["args"][k] == v for k, v in locked.items()), "training settings differ from E4_HANDOFF")
        info["settings"] = locked
        info["shards"] = obj["shards"]
        for k in ("updates_attempted", "updates_successful", "updates_amp_skipped", "sec"):
            info[k] = sum(row[k] for row in history)
        require(info["updates_attempted"] == info["updates_successful"] + info["updates_amp_skipped"],
                "invalid update counts")
        info["peak_vram_gb"] = max(row["peak_vram_gb"] for row in history)
        info["commit"] = obj["git_commit"]
    return model.to(ev.DEVICE).eval(), info



def evaluate(ev, model, mapping, wsi):
    paths = sorted(Path(ev.NUCLS_PT_DIR).glob("*.pt"))
    partitions, note = partition([slide(p.name) for p in paths], wsi)
    require(paths, "missing NuCLS data")
    tfm = ev.Compose([ev.ToUndirected(), ev.NormalizeData(read_json(ev.NORM_JSON)), ev.AddVirtualNode()])
    pan = [ev.build_probe_fold(ev.embed_graphs_node_level(
        model, sorted(Path(ev.PANNUKE_ROOT, fold).glob("*.pt")), tfm)) for fold in ev.FOLDS]
    require(len(pan) == 3 and all(pan), "incomplete PanNuke")
    data = {}
    config = {"schema": "E4-v2.1-raw", "probe_seed": 0, "ridge_lambda": 10, "unit": "F1_points",
              "groups": features(mapping), "feature_map": mapping or "unresolved",
              "norm_sha256": sha(ev.NORM_JSON), "transfer": [], "splits": []}
    require(ev.SEED == 0, "probe seed drift")
    # Preserve the locked score inputs to round() and record actual grouped test rows.
    class RecordedSplit(StratifiedGroupKFold):
        def split(self, X, y, groups):
            for train, test in super().split(X, y, groups):
                require(not np.intersect1d(groups[train], groups[test]).size, "group overlap")
                config["splits"].append(fingerprint([test.tolist(), groups[test].tolist()]))
                yield train, test

    with patch.object(ev, "round", lambda value, *args: value, create=True), \
            patch.object(ev, "StratifiedGroupKFold", RecordedSplit):
        data["pan"], pan_f1 = pannuke(ev, pan, config["groups"])
        del pan
        nu = ev.eval_nucls_f1(model, tfm)
        br = ev.eval_bracs_f1(model, tfm)
    if len(config["splits"]) == 10:
        # Official slide CSVs take precedence in eval_suite. Fingerprint the same lists.
        official = []
        for i in range(1, 6):
            train, test = [sorted(ev.pd.read_csv(Path(ev.NUCLS_SPLIT_DIR) /
                           f"fold_{i}_{side}.csv")["slide_name"].tolist()) for side in ("train", "test")]
            require(train and test and set(train).isdisjoint(test), "invalid official slide split")
            official.append(fingerprint([train, test]))
        config["splits"] = official + config["splits"]
    require(len(config["splits"]) == 15, "unexpected downstream split counts")
    for ds, key, values, offset in (("nucls", F1[1], nu, 0), ("bracs", F1[2], br["wsi_cv_all"], 5)):
        require(len(values["folds"]) == 5, "incomplete downstream folds")
        data[ds] = [{"id": config["splits"][offset+i], "metrics": {key: score}}
                    for i, score in enumerate(values["folds"])]

    config["wsi_status"] = note
    config["wsi_manifest"] = fingerprint(wsi)
    config["transfer_slides"] = {k: sorted(v) for k, v in partitions.items()}
    config["too_few_slides"] = []
    for name, ids in partitions.items():
        if len(ids) < 5:
            config["too_few_slides"].append(name)
            continue
        selected = [p for p in paths if slide(p.name) in ids]
        graphs = ev.build_probe_fold(ev.embed_graphs_node_level(model, selected, tfm))
        data[name] = transfer(ev, graphs)
        config["transfer"].append(name)
        del graphs
    return config, data, {"pannuke": pan_f1, "nucls": nu, "bracs": br}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--wsi", type=Path)
    parser.add_argument("--frozen-sha256", help="Pin an independently verified frozen weights-only file")
    args = parser.parse_args()
    path = args.checkpoint.resolve()
    out = args.out.resolve()
    require(not out.exists(), "output exists")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import eval_suite as ev

    digest = sha(path)
    if args.frozen_sha256:
        require(digest == args.frozen_sha256.lower() and not path.name.startswith("E4_"), "frozen hash mismatch")
        arm, seed = "frozen", None
    else:
        import re
        match = re.fullmatch(r"E4_(arm[AB])_seed([012])\.pt", path.name)
        require(match is not None, "expected E4 filename or --frozen-sha256")
        arm, seed = match[1], int(match[2])
        require(any(line.split() == [digest, path.name] for line in
                    (path.parent / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()),
                "checkpoint checksum mismatch")
    mapping = read_json(args.features) if args.features else None
    manifest = read_json(args.wsi) if args.wsi else None
    features(mapping)
    started = time.perf_counter()
    model, accounting = load_weights(ev, path, arm, seed)
    config, folds, downstream = evaluate(ev, model, mapping, manifest)
    config["code"] = {p.name: sha(p) for p in [Path(ev.__file__), HERE / "e4_companion.py",
                      HERE / "e4_aggregate.py", ROOT / "EXPERIMENT_PROTOCOL.md", ROOT / "EXPERIMENT_PROTOCOL_V2_1.md"]}
    result = dict(arm=arm, seed=seed, checkpoint_sha256=digest, config=config, folds=folds,
                  downstream=downstream, training=accounting, eval_seconds=time.perf_counter() - started)
    validate(result)
    payload = json.dumps(result, indent=2, allow_nan=False)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x", encoding="utf8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
