"""No checkpoints, graph files or learned probes. Use companion.transfer with fake scorers."""
import copy
import math
import unittest
from types import SimpleNamespace

import numpy as np

import e4_nucls_overlap as diag
from e4_nucls_audit import barcode, crosswalk


class Diagnostic(unittest.TestCase):
    def test_barcode_and_exclusion_bound(self):
        w = "TCGA-AA-0001-01Z-00-DX1.01234567-0123-0123-0123-0123456789AB"
        key = barcode(w)
        fn = key + "_id-example.pt"
        files = [fn, fn.replace("DX1", "DX2")]
        rows, unknown = crosswalk({w: 38}, {w}, files, 37)
        self.assertFalse(unknown)
        self.assertEqual(rows[key]["subset"], "overlap")
        self.assertEqual(rows[key[:-1] + "2"]["subset"], "nonoverlap")
        with self.assertRaises(ValueError):
            crosswalk({w: 37}, {w}, files, 37)
        other = w[:-1] + "C"
        with self.assertRaises(ValueError):
            crosswalk({w: 100, other: 100}, {w, other}, files, 37)

    def test_grouped_transfer(self):
        names = [f"TCGA-AA-{i:04}-DX1_id-{j}.pt" for i in range(16) for j in range(2)]
        graphs = [dict(fn=fn, y=np.arange(3)) for fn in names]

        def assemble(selected):
            return dict(H=np.ones((len(selected)*3, 2)), **dict.fromkeys(
                ("deg", "clust_deg2", "mean_cn", "pos", "rand_neg", "hop2_neg", "hop2_neg_cn"), np.ones(3)))

        ev = SimpleNamespace(assemble=assemble, train_reg_es=lambda *a: .25,
                             train_pair_reg_es=lambda *a: .4, train_edge_es=lambda *a: (.75, None))
        rows, parts = diag.probe(ev, graphs, names)
        self.assertEqual(len(rows), 5)
        self.assertEqual(set(rows[0]["metrics"]), diag.METRICS)
        parts[0]["train"].append(parts[0]["validation"][0])
        with self.assertRaises(ValueError):
            diag.validate_splits(parts, set(map(diag.slide, names)))

    def test_pairs(self):
        records = []
        for seed in range(3):
            for arm in ("armA", "armB"):
                rows = [{"id": str(i), "metrics": dict.fromkeys(diag.METRICS, .1*i + (.1*seed if arm == "armB" else 0))}
                        for i in range(5)]
                records.append(dict(arm=arm, seed=seed, config={}, splits={},
                                    folds={s: copy.deepcopy(rows) for s in diag.SUBSETS}))
        result = diag.summarize(records)
        self.assertEqual(len(result), 12)
        for item in result.values():
            self.assertAlmostEqual(item["mean"], .1)
            self.assertAlmostEqual(item["sd_ddof1"], .1)
            self.assertAlmostEqual(item["sd_ddof0"], .1*math.sqrt(2/3))
        with self.assertRaises(ValueError):
            diag.summarize(records[:-1])
        row = records[-1]["folds"]["overlap"][0]
        row["id"] = "drift"
        with self.assertRaises(ValueError):
            diag.summarize(records)
        row["id"] = "0"
        row["metrics"][next(iter(diag.METRICS))] = float("nan")
        with self.assertRaises(ValueError):
            diag.summarize(records)


if __name__ == "__main__":
    unittest.main()
