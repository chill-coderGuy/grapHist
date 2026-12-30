"""Synthetic E4 checks. No real weights, training or graph reads."""
import copy
import json
import unittest
from types import SimpleNamespace

import numpy as np

import e4_aggregate as agg
import e4_companion as comp


def mocks():
    config = {"schema": "E4-v2.1-raw", "probe_seed": 0, "ridge_lambda": 10, "unit": "F1_points",
              "groups": ["intensity", "morphology", "texture"], "transfer": []}
    records = []
    for seed in range(3):
        for arm in ("armA", "armB"):
            folds = {}
            for i, (dataset, n) in enumerate([("pan", 3), ("nucls", 5), ("bracs", 5)]):
                folds[dataset] = []
                for j in range(n):
                    scores = {agg.F1[i]: 51.0 if i == 2 and arm == "armB" else 50.0}
                    if i == 0:
                        scores.update(dict.fromkeys(agg.PAN, .5))
                        for group in config["groups"]:
                            scores.update({"mlp2:"+group: .5, "ridge:"+group: .5})
                        if arm == "armB":
                            scores.update(edge_rand_H=.6, edge_2hop_H=.58, feat_r2_H=.45)
                            scores[agg.SECONDARY[0]] = scores[agg.SECONDARY[1]] = .55
                    folds[dataset].append(dict(id=str(j), metrics=scores))
            records.append(dict(arm=arm, seed=seed, config=copy.deepcopy(config), folds=folds,
                                training=dict(sec=5, updates_attempted=10, updates_successful=10,
                                              settings={"lr": 1e-4}, shards=["test"], commit="mock")))
    return json.loads(json.dumps(records))


def set_b(records, name, values):
    for record, score in zip(records[1::2], values):
        for row in record["folds"]["pan"]:
            row["metrics"][name] = score


class Checks(unittest.TestCase):
    def test_boundaries(self):
        runs = mocks()
        result = agg.aggregate(runs)
        self.assertEqual(result["outcome"], "1a")
        self.assertTrue(result["secondary_pass"])
        self.assertTrue(result["downstream"][agg.F1[2]])
        self.assertFalse(agg.clears(dict(mean=.1, sd_ddof1=.05), .1))
        for k in ["edge_rand_H", "edge_2hop_H", "feat_r2_H"]:
            bad = mocks()
            set_b(bad, k, [bad[1]["folds"]["pan"][0]["metrics"][k] - 1e-6]*3)
            self.assertFalse(agg.aggregate(bad)["manipulation"])
        set_b(runs, "mlp2:texture", [.4]*3)
        set_b(runs, "ridge:texture", [.25]*3)
        self.assertEqual(agg.aggregate(runs)["morphology_flags"], [])
        set_b(runs, "mlp2:texture", [.39]*3)
        set_b(runs, agg.SECONDARY[1], [.54]*3)
        self.assertFalse(agg.aggregate(runs)["secondary_pass"])
        self.assertTrue(agg.aggregate(runs)["morphology_flags"])
        self.assertTrue(agg.aggregate(runs)["manipulation"])

    def test_sd_and_baseline(self):
        runs = mocks()
        set_b(runs, "edge_rand_H", [.56, .62, .68])
        frozen = dict(copy.deepcopy(runs[0]), arm="frozen", seed=None)
        result = agg.aggregate(runs + [frozen])
        s = result["B_minus_A"]["pan.edge_rand_H"]
        self.assertAlmostEqual(s["sd_ddof1"], .06)
        self.assertAlmostEqual(s["sd_ddof0"], np.std([.06, .12, .18]))
        self.assertFalse(result["manipulation"])
        self.assertEqual(result["A_minus_frozen"]["pan.edge_rand_H"]["mean"], 0)

    def test_errors(self):
        for kind in ["metric", "fold", "config", "training", "nan", "duplicate", "missing"]:
            runs = mocks()
            row = runs[0]["folds"]["pan"][1]
            if kind == "metric":
                del row["metrics"]["deg_r2_H"]
            elif kind == "fold":
                row["id"] = "different"
            elif kind == "training":
                runs[-1]["training"]["settings"]["lr"] = 1e-3
            elif kind == "config":
                runs[-1]["config"]["probe_seed"] = 1
            elif kind == "nan":
                row["metrics"]["deg_r2_H"] = float("nan")
            elif kind == "duplicate":
                runs.append(runs[1])
            else:
                runs.pop()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                agg.aggregate(runs)

    def test_failed(self):
        r = mocks()
        self.assertTrue(agg.aggregate(r[:-1], [("armB", 2)])["provisional"])
        with self.assertRaises(ValueError):
            agg.aggregate(r[:-3], [("armB", 2), ("armA", 2), ("armB", 1)])

    def test_diagnostics(self):
        x = np.vstack([np.eye(6), -np.eye(6)])
        scores = comp.representation(x + 3)
        self.assertAlmostEqual(scores["effective_rank"], 6)
        self.assertAlmostEqual(scores["pca5_variance"], 5/6)
        data = dict(X=np.tile(x, (1, 16)), H=x)
        m = comp.fold_metrics(data, data, np.arange(96)/100, {"texture": [0, 2]})
        self.assertAlmostEqual(m["mlp2:texture"], .01)
        self.assertGreater(m["ridge:texture"], 0)
        with self.assertRaises(ValueError):
            comp.features(dict(columns=[], source="test", verified=True))
        self.assertFalse(comp.features(None))
        parts, _ = comp.partition(["a", "b"], dict(source="test", verified=True, id_namespace="test",
            complete_after_filter=True, retained_training_wsis=["a"], slide_to_wsi={"a":"a", "b":"b"}))
        self.assertEqual(parts["nucls_overlap"], {"a"})
        self.assertIn("nucls_unverified", comp.partition(["a"], None)[0])

    def test_primary_capture(self):
        x = np.tile(np.vstack([np.eye(6), -np.eye(6)]), (1, 16))
        graphs = [[dict(fn=str(i), H=x, X=x) for i in range(3)] for _ in range(3)]
        ev = SimpleNamespace(FOLDS=["a", "b", "c"], r2_score=comp.r2_score,
                             eval_pannuke_f1=lambda _: {"pan": {"folds": [50.000001]*3}})

        def reg(*args):
            ev.r2_score(x, -x)
            return ev.r2_score(x, x)

        def probes(folds):
            return {"feat_r2_H": {"folds": [ev.train_reg_es(x, x) for _ in folds]}}

        ev.train_reg_es = reg
        ev.run_structural_probes = probes
        rows, _ = comp.pannuke(ev, graphs, {"texture": [0, 1]})
        self.assertEqual(rows[1]["metrics"]["mlp2:texture"], 1)
        self.assertEqual(rows[1]["metrics"][agg.F1[0]], 50.000001)
        self.assertIs(ev.train_reg_es, reg)

    def test_transfer(self):
        graphs = [dict(fn=f"s{i}_id-{k}.pt", H=np.ones((3, 2))*i, y=np.arange(3)) for i in range(15)
                  for k in range(2)]
        def assemble(group):
            return {"H": np.vstack([g["H"] for g in group]), **dict.fromkeys(
                ("pos", "rand_neg", "hop2_neg", "hop2_neg_cn", "deg", "clust_deg2", "mean_cn"), np.ones(3))}
        ev = SimpleNamespace(assemble=assemble, train_reg_es=lambda *x: .2, train_pair_reg_es=lambda *x: .3,
                             train_edge_es=lambda *x: (.7, None))
        out = comp.transfer(ev, graphs)
        self.assertEqual(len({x["id"] for x in out}), 5)
        self.assertEqual(out[0]["metrics"][agg.SECONDARY[2]], .3)


if __name__ == "__main__":
    unittest.main()
