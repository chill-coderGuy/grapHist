"""Offline E4/NuCLS barcode audit. Reads tar headers and packed tensors on CPU only."""
import argparse
import csv
import hashlib
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = HERE / "nucls_overlap_audit.json"
SHARDS = {"000062": (27279, 1), "000124": (29143, 0), "000248": (20574, 36)}
CHECKPOINTS = {f"E4_arm{arm}_seed{s}.pt" for arm in "AB" for s in range(3)}
CASE = r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lines(path):
    return path.read_text(encoding="utf-8-sig").splitlines()


def checkpoints():
    entries = [line.split() for line in lines(HERE / "SHA256SUMS.txt") if line.strip()]
    check(len(entries) == 6 and {name for _, name in entries} == CHECKPOINTS, "invalid E4 checksum list")
    for expected, name in entries:
        check(digest(HERE / name) == expected.lower(), "checkpoint checksum mismatch: " + name)
    return {name: value.lower() for value, name in entries}


def barcode(sample):
    match = re.fullmatch(fr"({CASE})-[A-Z0-9]{{3}}-[A-Z0-9]{{2}}-(DX\d+)\.[0-9a-fA-F-]{{36}}", sample)
    check(match, "malformed diagnostic sample ID: " + sample)
    return "-".join(match.groups())


def slide(filename):
    stem, sep, suffix = filename.partition("_id-")
    check(sep and re.fullmatch(CASE + r"-DX\d+", stem) and suffix.endswith(".pt"), "bad NuCLS filename")
    return stem


def inventory():
    names = [line.replace("\\", "/").split("/")[-1] for line in lines(ROOT / "nucls_graph_filenames.txt")]
    check(len(names) == len(set(names)) == 1694, "missing or duplicated NuCLS files")
    return sorted(names)


def packed_counts(path):
    import numpy as np
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    count = int(data["num_graphs"])
    excluded = set()
    for key, ptr in (("x", "node_ptr"), ("edge_attr", "edge_ptr")):
        values = data[key].numpy()
        offsets = data[ptr].numpy()
        check(len(offsets) == count + 1 and offsets[0] == 0 and offsets[-1] == len(values)
              and np.all(np.diff(offsets) > 0), "invalid packed offsets")
        # Same graph union as the trainer, without retaining graph identities.
        for start in range(0, len(values), 65536):
            bad = np.where(~np.isfinite(values[start:start + 65536]))[0] + start
            excluded.update(np.searchsorted(offsets[1:], bad, side="right").tolist())
    return count, int(data["num_wsis"]), len(excluded)


def crosswalk(candidates, train, files, dropped):
    lookup = {barcode(w): w for w in candidates}
    check(len(lookup) == len(candidates) and candidates.keys() <= train, "ambiguous or nontraining candidate")
    counts = Counter(map(slide, files))
    uncertain = sorted(w for w, n in candidates.items() if n <= dropped)
    rows = {}
    for key, count in sorted(counts.items()):
        wsi = lookup.get(key)
        check(wsi not in uncertain, "NuCLS match may have been fully excluded")
        rows[key] = dict(graphs=count, candidate_wsi=wsi, candidate_graphs=candidates.get(wsi, 0),
                         subset="overlap" if wsi else "nonoverlap")
    return rows, uncertain


def audit(tar_dir, packed_dir):
    csv_path = ROOT / "e4_candidate_wsis.csv"
    train_path = ROOT / "data/tcga/train_wsis.txt"
    train = set(lines(train_path))
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    candidates = {r["sample_id"]: int(r["candidate_graphs"]) for r in records}
    check(len(records) == len(candidates) == 104 and min(candidates.values()) > 0, "invalid candidate rows")
    files = inventory()
    paths = [csv_path, train_path, ROOT / "nucls_graph_filenames.txt", HERE / "SHA256SUMS.txt",
             Path(__file__), ROOT / "pack_kaggle_assets.py", ROOT / "src/train/train_phase1.py",
             ROOT / "eval_suite.py", ROOT / "e4_companion.py", ROOT / "e4_aggregate.py"]
    shards = {}
    total = Counter()
    for number, expected in SHARDS.items():
        stem = "graph-data-" + number
        tar, packed = tar_dir / (stem + ".tar"), packed_dir / (stem + "_train.pt")
        members = Counter()
        with tarfile.open(tar, "r:") as archive:
            for item in archive:
                if item.isfile() and item.name.endswith(".pt"):
                    sample = Path(item.name).name.split("_x")[0]
                    if sample in train:
                        members[sample] += 1
        count, unique, bad = packed_counts(packed)
        check((count, bad) == expected and count == members.total() and unique == len(members),
              "source/packed count mismatch: " + stem)
        shards[packed.name] = dict(candidate_graphs=members.total(), packed=count, excluded=bad,
                                   clean=count-bad, by_wsi=dict(members))
        total.update(members)
        paths.extend([tar, packed])
    check(total == candidates and total.total() == 76996, "per-WSI counts disagree with source archives")
    dropped = sum(row["excluded"] for row in shards.values())
    rows, uncertain = crosswalk(candidates, train, files, dropped)
    counts = {}
    for subset in ("overlap", "nonoverlap"):
        selected = [r["graphs"] for r in rows.values() if r["subset"] == subset]
        counts[subset] = dict(slides=len(selected), graphs=sum(selected))
    check(counts == {"overlap": dict(slides=16, graphs=259), "nonoverlap": dict(slides=108, graphs=1435)}
          and dropped == 37 and len(uncertain) == 4, "unexpected crosswalk totals")
    return dict(schema="E4-NuCLS-overlap-v1", subset_counts=counts, slides=rows,
                key="TCGA case barcode plus diagnostic slide suffix (DX number). UUID absent in NuCLS.",
                candidate_wsis=len(total), candidate_graphs=total.total(), excluded=dropped,
                clean_graphs=total.total()-dropped, shards=shards, training_allowlist_count=len(train),
                complete_post_filter_inventory=False, unresolved_retention=uncertain,
                evidence="Archive training counts agree per shard and per WSI in aggregate. "
                         "Every matching WSI exceeds the total exclusion budget. "
                         "Packed tensors lack WSI identifiers. No ambiguous WSI matches NuCLS.",
                scope="E4 continued training only. Original GrapHist pretraining overlap unknown.",
                inputs={p.name: {"path": p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT)
                                 else p.parent.parent.name + "/data/" + p.name, "sha256": digest(p)} for p in paths},
                checkpoints=checkpoints(), filenames_sha256=digest(ROOT / "nucls_graph_filenames.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar-dir", type=Path)
    parser.add_argument("--packed-dir", type=Path, default=ROOT / "kaggle_stage/data/tcga_packed")
    args = parser.parse_args()
    if not args.tar_dir:
        cache = Path.home() / ".cache/huggingface/hub"
        choices = [p for p in cache.glob("datasets--*graph-tcga*/snapshots/*/data")
                   if all((p / f"graph-data-{n}.tar").exists() for n in SHARDS)]
        check(len(choices) == 1, "supply --tar-dir pointing to the three original archives")
        args.tar_dir = choices[0]
    result = audit(args.tar_dir.resolve(), args.packed_dir.resolve())
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    with AUDIT.open("x", encoding="utf-8") as out:
        out.write(payload)
    print(result["subset_counts"], result["clean_graphs"], len(result["unresolved_retention"]))
