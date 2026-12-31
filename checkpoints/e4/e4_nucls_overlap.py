"""NuCLS-only E4 overlap diagnostic. Default is input validation. --run executes probes."""
import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from e4_nucls_audit import AUDIT, HERE, ROOT, check, checkpoints, digest, inventory, slide

sys.path.insert(0, str(ROOT))
import e4_aggregate as agg
import e4_companion as companion

SUBSETS = ("overlap", "nonoverlap")
METRICS = {*agg.EDGES, *agg.SECONDARY, "deg_r2_H"}


def preflight():
    audit = agg.read_json(AUDIT)
    check(audit["schema"] == "E4-NuCLS-overlap-v1" and not audit["complete_post_filter_inventory"],
          "wrong audit scope")
    for source in audit["inputs"].values():
        path = ROOT / source["path"]
        if path.suffix in {".py", ".csv", ".txt"}:
            check(digest(path) == source["sha256"], "source drift: " + path.name)
    check(checkpoints() == audit["checkpoints"], "checkpoint drift")
    names = inventory()
    check(all(slide(fn) == companion.slide(fn) for fn in names), "slide parsing drift")
    counts = Counter(map(slide, names))
    check(counts == {k: v["graphs"] for k, v in audit["slides"].items()}, "slide count drift")
    groups = {key: [] for key in SUBSETS}
    for fn in names:
        row = audit["slides"][slide(fn)]
        check(row["subset"] == ("overlap" if row["candidate_graphs"] > audit["excluded"] else "nonoverlap")
              and bool(row["candidate_wsi"]) == (row["subset"] == "overlap"), "ambiguous slide assignment")
        groups[row["subset"]].append(fn)
    for key, expected in zip(SUBSETS, [(16, 259), (108, 1435)]):
        check((len(set(map(slide, groups[key]))), len(groups[key])) == expected, "wrong subset size")
    return audit, groups


def validate_splits(parts, expected):
    check(len(parts) == 5, "expected five folds")
    seen = Counter()
    for fold in parts:
        check(set(fold) == {"train", "validation", "test"} and all(fold.values()), "missing split")
        flat = [s for group in fold.values() for s in group]
        check(len(flat) == len(expected) and set(flat) == expected, "slide leakage or missing slide")
        seen.update(fold["test"])
    check(seen == Counter(expected), "test slides must occur exactly once")


def probe(ev, graphs, names):
    # Observe membership at assembly time. The companion controls order, splits and all probe calls.
    check([g["fn"] for g in graphs] == names, "graph order drift")
    assemble = ev.assemble
    calls = []

    def record(selected):
        calls.append(sorted({companion.slide(g["fn"]) for g in selected}))
        return assemble(selected)

    with patch.object(ev, "assemble", record):
        rows = companion.transfer(ev, graphs)
    check(len(rows) == 5 and len(calls) == 15, "unexpected transfer fold layout")
    parts = [dict(train=calls[i], validation=calls[i+1], test=calls[i+2]) for i in range(0, 15, 3)]
    validate_splits(parts, set(map(slide, names)))
    return rows, parts


def summarize(records):
    by_key = {(r["arm"], r["seed"]): r for r in records}
    expected = {(arm, s) for arm in ("armA", "armB") for s in range(3)}
    check(len(records) == 6 and set(by_key) == expected, "need exactly six unique E4 runs")
    ref = by_key["armA", 0]
    for run in records:
        check(run["config"] == ref["config"] and run["splits"] == ref["splits"], "mismatched protocol or slides")
        check(set(run["folds"]) == set(SUBSETS), "incomplete subsets")
        for subset, rows in run["folds"].items():
            ids = [row["id"] for row in rows]
            check(len(set(ids)) == len(rows) == 5 and all(ids) and
                  ids == [row["id"] for row in ref["folds"][subset]], "mismatched folds")
            for row in rows:
                scores = row["metrics"]
                check(set(scores) == METRICS and all(type(v) in (float, int) and math.isfinite(v)
                                                    for v in scores.values()), "invalid probe metrics")
    return agg.compare([(by_key["armA", s], by_key["armB", s]) for s in range(3)])


def evaluate(ev, audit, groups):
    check(ev.SEED == 0, "probe seed drift")
    directory = Path(ev.NUCLS_PT_DIR)
    check(sorted(p.name for p in directory.glob("*.pt")) == inventory(), "NuCLS file inventory changed")
    norm = Path(ev.NORM_JSON)
    tfm = ev.Compose([ev.ToUndirected(), ev.NormalizeData(agg.read_json(norm)), ev.AddVirtualNode()])
    records = []
    for arm in ("armA", "armB"):
        for seed in range(3):
            name = f"E4_{arm}_seed{seed}.pt"
            model, info = companion.load_weights(ev, HERE / name, arm, seed)
            check(sorted(info["shards"]) == sorted(audit["shards"]), "training shards differ from audit")
            folds, splits = {}, {}
            for key, names in groups.items():
                selected = [str(directory / fn) for fn in names]
                graphs = ev.build_probe_fold(ev.embed_graphs_node_level(model, selected, tfm))
                folds[key], splits[key] = probe(ev, graphs, names)
                del graphs
            del model
            config = dict(commit=info["commit"], settings=info["settings"], probe_seed=ev.SEED)
            records.append(dict(arm=arm, seed=seed, checkpoint=name, config=config, folds=folds, splits=splits))
    return dict(schema="E4-NuCLS-diagnostic-v1", audit_sha256=digest(AUDIT), runner_sha256=digest(Path(__file__)),
                norm_sha256=digest(norm), checkpoints=audit["checkpoints"], subsets=audit["subset_counts"],
                scope=audit["scope"], statistic="Within each subset, average five B-A folds per seed, "
                "then mean and sample and population SD across three paired seeds. Descriptive only.",
                paired_B_minus_A=summarize(records), runs=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly execute all six NuCLS evaluations")
    args = parser.parse_args()
    os.chdir(ROOT)
    audit, groups = preflight()
    if not args.run:
        print("Preflight only", audit["subset_counts"])
        return
    output = HERE / "nucls_overlap_results.json"
    check(not output.exists(), "diagnostic results exist")
    import eval_suite as ev
    payload = json.dumps(evaluate(ev, audit, groups), allow_nan=False, indent=2)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
