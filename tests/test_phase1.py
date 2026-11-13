# Copyright (c) 2026 Jose Luis del Valle <joseluisdelvalle@gmail.com>
# Released under the MIT License (see LICENSE).
"""Offline tests of step 4 (Phase 1). They use SYNTHETIC distances only: no network, no images, no real data.

    python -m unittest discover -s tests -v
"""
import contextlib
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import phase1_calibration as p1  # noqa: E402
from make_step3_sample import ALTERING, BENIGN, make_sample  # noqa: E402

N_HALF, MIN_CELL, RESAMPLES = 120, 40, 60


def run(in_dir, out_dir, *extra):
    """Run the script in-process, as the command line would; returns what it printed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = p1.main(["--in", str(in_dir), "--out", str(out_dir), "--allow-unpinned", "--resamples", str(RESAMPLES),
                        "--min-per-cell", str(MIN_CELL), *extra])
    assert code == 0
    return buf.getvalue()


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def hist(values):
    return np.bincount(np.asarray(values), minlength=65)


class PureFunctions(unittest.TestCase):
    def test_derive_seed_is_the_rule_of_steps_2_and_3(self):
        expected = int.from_bytes(hashlib.sha256(b"20261029|phase1_bootstrap").digest()[:8], "big")
        self.assertEqual(p1.derive_seed(20261029, "phase1_bootstrap"), expected)
        self.assertEqual(expected, 6748762009675199344)
        self.assertNotEqual(p1.derive_seed(20261029, "phase1_bootstrap"), p1.derive_seed(20261029, "other"))

    def test_protocol_values(self):
        self.assertEqual((p1.ALPHA, p1.BETA, p1.MIN_PER_CELL, p1.N_RESAMPLES, p1.N_BITS), (0.05, 0.05, 200, 2000, 64))
        self.assertEqual(p1.HASHES, ("ahash", "dhash", "phash", "whash"))
        self.assertEqual(p1.FAMILY_LEVEL / len(p1.HASHES), 0.0125)

    def test_thresholds_by_hand(self):
        f = np.zeros(65)
        g = np.ones(65)
        f[:6] = [0.9, 0.5, 0.2, 0.08, 0.04, 0.01]          # first k with F <= 0.05 is 4
        g[:4] = [0.01, 0.03, 0.05, 0.2]                    # last k with G <= 0.05 is 2
        self.assertEqual(p1.thresholds(f, g), (4, 2))
        g[0] = 0.051                                       # G(0) above beta: no acceptance threshold
        g[1:] = 1.0
        self.assertEqual(p1.thresholds(f, g), (4, None))
        self.assertEqual(p1.thresholds(np.zeros(65), np.zeros(65)), (0, 64))

    def test_a_rate_exactly_at_the_target_counts_as_met(self):
        # 20 benign copies, exactly one above 3 bits: F(3) = 1/20 = 5%. In floating point 1 - 19/20 is slightly
        # above 0.05, so the comparison needs the tolerance; the protocol reads "<=".
        d = np.array([[0]] * 19 + [[9]], dtype=np.int16)
        e = np.array([[0]] + [[30]] * 19, dtype=np.int16)   # one of 20 edited copies at distance 0: G(0) = 5%
        h = p1.cell_histograms(np.hstack([d, e]))
        f, g = p1.curves(h, [0], [1])
        self.assertGreater(1 - 19 / 20, 0.05)
        self.assertEqual(p1.thresholds(f, g), (0, 29))
        self.assertAlmostEqual(f[0], 0.05)
        self.assertAlmostEqual(g[29], 0.05)

    def test_cells_weigh_the_same_whatever_their_size(self):
        # benign cell A: 100 copies, none above 0. Benign cell B: 10 copies, all at 8.
        d = np.full((100, 3), -1, dtype=np.int16)
        d[:, 0] = 0
        d[:10, 1] = 8
        d[:, 2] = 40
        f, g = p1.curves(p1.cell_histograms(d), [0, 1], [2])
        self.assertAlmostEqual(f[0], 0.5)                  # (0 + 1) / 2, not 10 / 110
        self.assertAlmostEqual(f[7], 0.5)
        self.assertAlmostEqual(f[8], 0.0)

    def test_originals_without_a_copy_are_not_in_the_denominator(self):
        d = np.array([[5, -1], [5, -1], [5, 0], [5, 20]], dtype=np.int16)
        h = p1.cell_histograms(d)
        self.assertEqual(h[1].sum(), 2)
        f, g = p1.curves(h, [0], [1])
        self.assertAlmostEqual(g[0], 0.5)                  # 1 of 2 usable copies, not 1 of 4

    def test_reference_points(self):
        f = np.zeros(65)
        g = np.ones(65)
        f[:5] = [0.8, 0.4, 0.2, 0.1, 0.0]
        g[:5] = [0.0, 0.1, 0.2, 0.6, 0.9]
        eer, youden = p1.reference_points(f, g)
        self.assertEqual(eer, 2)                           # F = G = 0.2
        self.assertEqual(youden, 2)                        # 1 - 0.2 - 0.2 = 0.6 is the maximum
        f[:3] = [0.5, 0.3, 0.3]
        g[:3] = [0.1, 0.3, 0.3]                            # ties at k = 1 and 2: the smallest wins
        self.assertEqual(p1.reference_points(f, g), (1, 0))

    def test_auc_against_brute_force(self):
        rng = np.random.default_rng(3)
        e, b = rng.integers(0, 30, 200), rng.integers(0, 12, 300)
        brute = np.mean([(x > y) + 0.5 * (x == y) for x in e for y in b])
        self.assertAlmostEqual(p1.auc_from_hist(hist(e), hist(b)), brute, places=12)
        self.assertEqual(p1.auc_from_hist(hist([5, 5]), hist([5, 5, 5])), 0.5)
        self.assertEqual(p1.auc_from_hist(hist([9]), hist([1, 2])), 1.0)

    def test_wilcoxon_against_scipy(self):
        rng = np.random.default_rng(5)
        x = np.round(rng.normal(0.4, 2.0, 400), 1)         # rounded: ties and exact zeros
        self.assertTrue((x == 0).any())
        mine = p1.wilcoxon_greater(x)
        ref = stats.wilcoxon(x, zero_method="wilcox", correction=False, alternative="greater", method="asymptotic")
        self.assertAlmostEqual(mine["w_plus"], float(ref.statistic), places=9)
        self.assertAlmostEqual(mine["p_value"], float(ref.pvalue), places=12)
        self.assertEqual(mine["n_used"], int((x != 0).sum()))
        self.assertEqual(mine["n_zero"], int((x == 0).sum()))
        self.assertGreater(p1.wilcoxon_greater(-np.abs(x) - 1)["p_value"], 0.999)
        self.assertIsNone(p1.wilcoxon_greater(np.zeros(5))["p_value"])

    def test_clopper_pearson(self):
        lo, hi = p1.clopper_pearson(10, 200)
        self.assertAlmostEqual(lo, 0.0242, places=4)
        self.assertAlmostEqual(hi, 0.0900, places=4)
        ref = stats.binomtest(10, 200).proportion_ci(0.95, method="exact")
        self.assertAlmostEqual(lo, ref.low, places=12)
        self.assertAlmostEqual(hi, ref.high, places=12)
        self.assertEqual(p1.clopper_pearson(0, 50)[0], 0.0)
        self.assertEqual(p1.clopper_pearson(50, 50)[1], 1.0)
        self.assertAlmostEqual(p1.clopper_pearson(0, 50)[1], 1 - 0.025 ** (1 / 50), places=12)

    def test_betabinomial_fit_recovers_known_parameters(self):
        pmf = np.exp(p1.betabinomial_logpmf(2.0, 30.0))
        self.assertAlmostEqual(pmf.sum(), 1.0, places=12)
        np.testing.assert_allclose(pmf, stats.betabinom.pmf(np.arange(65), 64, 2.0, 30.0), rtol=1e-10)
        a, b, _ = p1.fit_betabinomial(pmf)
        self.assertAlmostEqual(a, 2.0, places=3)
        self.assertAlmostEqual(b, 30.0, places=2)
        a2, b2, _ = p1.fit_betabinomial(pmf * 1234.5)       # the scale of the weights does not matter
        self.assertAlmostEqual(a2, a, places=3)
        f = 1 - np.cumsum(pmf)
        f[-1] = 0
        g = np.cumsum(np.exp(p1.betabinomial_logpmf(3.0, 5.0)))
        self.assertEqual(p1.betabinomial_thresholds((2.0, 30.0), (3.0, 5.0)), p1.thresholds(f, g))

    def test_describe(self):
        d = p1.describe(hist([0, 0, 1, 2, 10]))
        self.assertEqual((d["n"], d["median"], d["min"], d["max"]), (5, 1.0, 0, 10))
        self.assertAlmostEqual(d["share_at_0"], 0.4)
        self.assertAlmostEqual(d["p95"], float(np.percentile([0, 0, 1, 2, 10], 95)))
        self.assertEqual(p1.describe(np.zeros(65, int)), dict(n=0))

    def test_threshold_summary(self):
        s = p1.summarise_threshold([5] * 50 + [6] * 50 + [-1] * 10)
        self.assertEqual((s["mode"], s["low"], s["high"], s["n_defined"]), (5, 5, 6, 100))
        s = p1.summarise_threshold([4] + [5] * 97 + [7, 7])
        self.assertEqual((s["mode"], s["low"], s["high"]), (5, 5, 5))
        self.assertEqual(p1.summarise_threshold([-1, -1])["mode"], None)

    def test_version_check(self):
        self.assertEqual(p1.check_versions(dict(p1.PINNED)), [])
        found = dict(p1.PINNED, scipy="0.0")
        self.assertEqual(p1.check_versions(found), [("scipy", p1.PINNED["scipy"], "0.0")])


class Bootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        n = 90
        d = np.empty((n, 5), dtype=np.int16)
        d[:, 0] = rng.binomial(64, 0.02, n)
        d[:, 1] = rng.binomial(64, 0.06, n)
        d[:, 2] = np.where(rng.random(n) < 0.03, 0, rng.binomial(64, 0.3, n))
        d[:, 3] = np.where(rng.random(n) < 0.5, -1, rng.binomial(64, 0.2, n))       # half the originals lack it
        d[:, 4] = 64                                                                # a cell left out of the averages
        cls.d, cls.benign, cls.altering = d, [0, 1], [2, 3]
        cls.w = p1.resample_counts(123, 40, n)

    def test_resamples_are_draws_with_replacement_and_repeatable(self):
        self.assertEqual(self.w.shape, (40, 90))
        self.assertTrue((self.w.sum(axis=1) == 90).all())
        np.testing.assert_array_equal(self.w, p1.resample_counts(123, 40, 90))
        self.assertFalse(np.array_equal(self.w, p1.resample_counts(124, 40, 90)))

    def test_matches_a_slow_reference_and_does_not_depend_on_the_batch(self):
        fast = p1.bootstrap(self.d, self.w, self.benign, self.altering)
        other = p1.bootstrap(self.d, self.w, self.benign, self.altering, batch=7)
        for key in fast:
            np.testing.assert_allclose(fast[key], other[key], rtol=0, atol=1e-12)
        for r in range(self.w.shape[0]):
            drawn = np.repeat(np.arange(90), self.w[r].astype(int))      # the resample, one row per draw
            h = p1.cell_histograms(self.d[drawn])
            f, g = p1.curves(h, self.benign, self.altering)
            tau_high, tau_low = p1.thresholds(f, g)
            self.assertEqual(fast["tau_high"][r], tau_high)
            self.assertEqual(fast["tau_low"][r], -1 if tau_low is None else tau_low)
            hb = h[self.benign].sum(axis=0)
            self.assertAlmostEqual(fast["auc_pooled"][r], p1.auc_from_hist(h[self.altering].sum(axis=0), hb), places=10)
            for i, j in enumerate(self.altering):
                self.assertAlmostEqual(fast["auc_cell"][r, i], p1.auc_from_hist(h[j], hb), places=10)
        self.assertFalse(fast["empty_cell"].any())

    def test_weights_of_one_give_the_point_estimate(self):
        ones = np.ones((1, 90), dtype=np.float32)
        b = p1.bootstrap(self.d, ones, self.benign, self.altering)
        f, g = p1.curves(p1.cell_histograms(self.d), self.benign, self.altering)
        tau_high, tau_low = p1.thresholds(f, g)
        self.assertEqual((b["tau_high"][0], b["tau_low"][0]), (tau_high, -1 if tau_low is None else tau_low))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="p1s4_test_"))
        cls.src = make_sample(cls.tmp / "step3", N_HALF, seed=7)
        cls.out = cls.tmp / "out"
        cls.printed = run(cls.src, cls.out)
        cls.meta = json.loads((cls.out / "run_metadata.json").read_text())
        cls.thr = json.loads((cls.out / "thresholds.json").read_text())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fresh(self, name):
        path = self.tmp / name
        shutil.rmtree(path, ignore_errors=True)
        return path

    # ---- records
    def test_outputs_and_their_checksums(self):
        listed = self.meta["outputs_sha256"]
        on_disk = {str(p.relative_to(self.out)) for p in self.out.rglob("*") if p.is_file()} - {"run_metadata.json"}
        self.assertEqual(set(listed), on_disk)
        self.assertEqual(len([n for n in listed if n.startswith("figures/")]), 12)
        for name, digest in listed.items():
            self.assertEqual(hashlib.sha256((self.out / name).read_bytes()).hexdigest(), digest, name)
        self.assertFalse(list(self.out.rglob("*.part")))

    def test_run_metadata(self):
        m = self.meta
        self.assertEqual(m["script_sha256"], p1.sha256_file(HERE.parent / "phase1_calibration.py"))
        self.assertEqual(m["settings"]["seed"], 20261029)
        self.assertEqual(m["settings"]["bootstrap_seed"], 6748762009675199344)
        self.assertEqual((m["settings"]["alpha"], m["settings"]["beta"]), (0.05, 0.05))
        self.assertFalse(m["settings"]["protocol_values"])              # the tests use fewer resamples: recorded
        for name in p1.READ_FILES:
            self.assertEqual(m["inputs"]["verified_sha256"][name], p1.sha256_file(self.src / name))
        self.assertEqual(m["inputs"]["calibration_originals"], N_HALF)
        self.assertGreater(m["inputs"]["test_rows_discarded"], 0)
        self.assertEqual(m["inputs"]["calibration_reference_pairs"], N_HALF)
        self.assertEqual(set(m["environment"]["packages"]), set(p1.PINNED))
        self.assertIn("tau_high", m["definitions"])

    def test_thresholds_file(self):
        t = self.thr
        self.assertEqual(set(t["thresholds"]), set(p1.HASHES))
        self.assertEqual(t["protocol"]["alpha"], 0.05)
        self.assertEqual(t["source"]["half"], "calibration")
        self.assertEqual(t["source"]["step3_distances_sha256"], p1.sha256_file(self.src / "distances.csv"))
        self.assertEqual(sorted(t["cells_in_averages"] + t["cells_descriptive_only"]), sorted(BENIGN + ALTERING))
        for h in p1.HASHES:
            self.assertEqual(t["thresholds"][h]["tau_high"], self.meta["results"][h]["tau_high"])

    # ---- the numbers, recomputed here from the CSV with plain Python
    def test_curves_and_thresholds_recomputed_independently(self):
        included = set(self.thr["cells_in_averages"])
        per = {}
        for r in rows(self.src / "distances.csv"):
            if r["half"] == "calibration" and r["cell"] in included:
                per.setdefault((r["hash"], r["stratum"], r["cell"]), []).append(int(r["distance_bits"]))
        curve = {(r["hash"], int(r["k"])): (float(r["F"]), float(r["G"])) for r in rows(self.out / "step13_curves.csv")}
        for h in p1.HASHES:
            ben = [v for (hh, s, _), v in per.items() if hh == h and s == "benign"]
            alt = [v for (hh, s, _), v in per.items() if hh == h and s == "altering"]
            F = [sum(sum(d > k for d in v) / len(v) for v in ben) / len(ben) for k in range(65)]
            G = [sum(sum(d <= k for d in v) / len(v) for v in alt) / len(alt) for k in range(65)]
            for k in range(65):
                self.assertAlmostEqual(curve[(h, k)][0], F[k], places=8)
                self.assertAlmostEqual(curve[(h, k)][1], G[k], places=8)
            tau_high = min(k for k in range(65) if F[k] <= 0.05 + 1e-12)
            lows = [k for k in range(65) if G[k] <= 0.05 + 1e-12]
            self.assertEqual(self.thr["thresholds"][h]["tau_high"], tau_high)
            self.assertEqual(self.thr["thresholds"][h]["tau_low"], max(lows) if lows else None)

    def test_cell_table_agrees_with_the_curves(self):
        cells = rows(self.out / "step15_cells.csv")
        self.assertEqual(len(cells), 4 * 39)
        for t in rows(self.out / "step13_thresholds.csv"):
            mine = [r for r in cells if r["hash"] == t["hash"] and r["in_averages"] == "yes"]
            ben = [r for r in mine if r["stratum"] == "benign"]
            self.assertAlmostEqual(np.mean([int(r["above_tau_high"]) / int(r["usable_originals"]) for r in ben]),
                                   float(t["F_at_tau_high"]), places=8)
            self.assertAlmostEqual(sum(float(r["false_alarm_points"]) for r in ben), 100 * float(t["F_at_tau_high"]),
                                   places=2)
            alt = [r for r in mine if r["stratum"] == "altering"]
            self.assertAlmostEqual(np.mean([float(r["share_at_distance_0"]) for r in alt]), float(t["G_at_0"]), places=5)
            worst = [r for r in cells if r["hash"] == t["hash"] and r["worst"]]
            self.assertEqual(len(worst), 2)
            top = max(ben, key=lambda r: float(r["share_above_tau_high"]))
            self.assertEqual([r["cell"] for r in worst if r["stratum"] == "benign"], [top["cell"]])
            for r in mine:
                lo, hi = stats.binomtest(int(r["above_tau_high"]), int(r["usable_originals"])).proportion_ci(0.95, "exact")
                self.assertAlmostEqual(float(r["share_above_ci_low"]), lo, places=5)
                self.assertAlmostEqual(float(r["share_above_ci_high"]), hi, places=5)

    def test_summary_counts_and_unrelated_pairs(self):
        s = {(r["hash"], r["group"]): r for r in rows(self.out / "step11_summary.csv")}
        counts = {r["cell"]: int(r["n_ok"]) for r in rows(self.src / "cell_counts.csv") if r["half"] == "calibration"}
        for h in p1.HASHES:
            self.assertEqual(int(s[(h, "benign")]["n"]), sum(counts[c] for c in BENIGN))
            self.assertEqual(int(s[(h, "altering")]["n"]), sum(counts[c] for c in ALTERING))
            self.assertEqual(int(s[(h, "unrelated")]["n"]), N_HALF)
            for c in BENIGN + ALTERING:
                self.assertEqual(int(s[(h, c)]["n"]), counts[c])
            pairs = [int(r["distance_bits"]) for r in rows(self.src / "reference_pairs.csv")
                     if r["half"] == "calibration" and r["hash"] == h]
            self.assertAlmostEqual(float(s[(h, "unrelated")]["median"]), float(np.median(pairs)))
        self.assertEqual(len(rows(self.out / "step11_distance_counts.csv")), 4 * (3 + 39) * 65)

    def test_separation_tables(self):
        w = rows(self.out / "step12_wilcoxon.csv")
        self.assertEqual([r["hash"] for r in w], list(p1.HASHES))
        for r in w:
            self.assertEqual(int(r["originals"]), N_HALF)
            self.assertEqual(float(r["level"]), 0.0125)
            self.assertEqual(r["significant"], "yes")       # the synthetic edits are far larger than the benign changes
        auc = rows(self.out / "step12_auc.csv")
        self.assertEqual(len(auc), 4 * (1 + len([c for c in self.thr["cells_in_averages"] if c in ALTERING])))
        for r in auc:
            self.assertLessEqual(float(r["ci_low"]), float(r["ci_high"]))
            self.assertTrue(0 <= float(r["auc"]) <= 1)

    def test_bootstrap_tables(self):
        b = rows(self.out / "step14_bootstrap.csv")
        self.assertEqual(len(b), 8)
        dist = rows(self.out / "step14_bootstrap_distribution.csv")
        for r in b:
            self.assertEqual(int(r["resamples"]), RESAMPLES)
            total = sum(int(x["resamples"]) for x in dist if (x["hash"], x["threshold"]) == (r["hash"], r["threshold"]))
            self.assertEqual(total, RESAMPLES)
            if r["mode"] != "":
                self.assertLessEqual(int(r["range_low"]), int(r["mode"]))
                self.assertLessEqual(int(r["mode"]), int(r["range_high"]))
        self.assertEqual(len(rows(self.out / "step14_betabinomial.csv")), 8)

    # ---- behaviour
    def test_same_input_gives_the_same_files(self):
        again = self.fresh("again")
        run(self.src, again)
        second = json.loads((again / "run_metadata.json").read_text())["outputs_sha256"]
        self.assertEqual(second, self.meta["outputs_sha256"])

    def test_the_test_half_cannot_change_any_result(self):
        # Same sample, but every distance of the test half replaced by another value.
        poisoned = make_sample(self.fresh("poisoned_step3"), N_HALF, seed=7, poison_test=True)
        self.assertNotEqual(p1.sha256_file(poisoned / "distances.csv"), p1.sha256_file(self.src / "distances.csv"))
        self.assertEqual((poisoned / "cell_counts.csv").read_bytes(), (self.src / "cell_counts.csv").read_bytes())
        out = self.fresh("poisoned_out")
        run(poisoned, out)
        for name in self.meta["outputs_sha256"]:
            if name != "thresholds.json":                   # it records the SHA-256 of distances.csv
                self.assertEqual((out / name).read_bytes(), (self.out / name).read_bytes(), name)
        other = json.loads((out / "thresholds.json").read_text())
        self.assertEqual(other["thresholds"], self.thr["thresholds"])
        self.assertEqual(other["cells_in_averages"], self.thr["cells_in_averages"])

    def test_a_cell_below_the_minimum_is_described_but_left_out(self):
        # removal_a20 has enough calibration copies but too few TEST copies: the rule looks at both halves.
        src = make_sample(self.fresh("small_step3"), N_HALF, seed=7, test_availability={"removal_a20": 0.1})
        counts = {(r["half"], r["cell"]): int(r["n_ok"]) for r in rows(src / "cell_counts.csv")}
        self.assertGreaterEqual(counts[("calibration", "removal_a20")], MIN_CELL)
        self.assertLess(counts[("test", "removal_a20")], MIN_CELL)
        out = self.fresh("small_out")
        run(src, out)
        thr = json.loads((out / "thresholds.json").read_text())
        self.assertEqual(thr["cells_descriptive_only"], ["removal_a20"])
        cell = {(r["hash"], r["cell"]): r for r in rows(out / "step15_cells.csv")}
        self.assertEqual(cell[("ahash", "removal_a20")]["in_averages"], "no")
        self.assertEqual(cell[("ahash", "removal_a20")]["worst"], "")
        self.assertGreater(int(cell[("ahash", "removal_a20")]["usable_originals"]), 0)     # still described
        self.assertNotIn("removal_a20", {r["scope"] for r in rows(out / "step12_auc.csv")})
        t = {r["hash"]: r for r in rows(out / "step13_thresholds.csv")}
        for h in p1.HASHES:
            alt = [r for (hh, c), r in cell.items() if hh == h and r["stratum"] == "altering" and r["in_averages"] == "yes"]
            self.assertEqual(len(alt), 14)
            self.assertAlmostEqual(np.mean([float(r["share_at_distance_0"]) for r in alt]), float(t[h]["G_at_0"]), places=5)

    def test_tau_low_is_reported_when_it_exists(self):
        src = make_sample(self.fresh("clean_step3"), N_HALF, seed=7, zero_share=(0, 0, 0, 0, 0))
        out = self.fresh("clean_out")
        run(src, out, "--no-figures")
        thr = json.loads((out / "thresholds.json").read_text())
        meta = json.loads((out / "run_metadata.json").read_text())
        self.assertFalse(meta["settings"]["figures"])
        self.assertFalse((out / "figures").exists())
        for h in p1.HASHES:
            self.assertIsInstance(thr["thresholds"][h]["tau_low"], int)
        t = {r["hash"]: r for r in rows(out / "step13_thresholds.csv")}
        cells = rows(out / "step15_cells.csv")
        for h in p1.HASHES:
            self.assertLessEqual(float(t[h]["G_at_tau_low"]), 0.05 + 1e-9)
            alt = [r for r in cells if r["hash"] == h and r["stratum"] == "altering"]
            self.assertAlmostEqual(np.mean([float(r["share_at_or_below_tau_low"]) for r in alt]),
                                   float(t[h]["G_at_tau_low"]), places=5)
            self.assertEqual([r["worst"] for r in alt if r["worst"]], ["most misses"])

    # ---- refusals: nothing is written
    def refused(self, src, name, *extra, allow=True):
        out = self.fresh(name)
        argv = ["--in", str(src), "--out", str(out), "--resamples", "5", "--min-per-cell", str(MIN_CELL), *extra]
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
            p1.main(argv + (["--allow-unpinned"] if allow else []))
        self.assertFalse(out.exists() and any(out.iterdir()))
        return str(cm.exception)

    def copy_of_source(self, name):
        path = self.fresh(name)
        shutil.copytree(self.src, path)
        return path

    def test_stops_if_a_step3_file_changed(self):
        for name in p1.READ_FILES:
            src = self.copy_of_source("tampered_step3")
            with open(src / name, "a") as f:
                f.write("\n")
            self.assertIn("SHA-256", self.refused(src, "tampered_out"))

    def test_stops_if_a_step3_file_is_missing(self):
        src = self.copy_of_source("missing_step3")
        (src / "cell_counts.csv").unlink()
        self.assertIn("missing", self.refused(src, "missing_out"))

    def test_stops_if_step3_sanity_check_failed(self):
        src = make_sample(self.fresh("insane_step3"), 30, seed=7, sanity_passed=False)
        self.assertIn("sanity", self.refused(src, "insane_out"))

    def test_stops_if_step3_ran_unpinned_unless_allowed(self):
        src = self.copy_of_source("unpinned_step3")
        meta = json.loads((src / "run_metadata.json").read_text())
        meta["unpinned_packages"] = [dict(package="ImageHash", pinned="4.3.2", found="4.3.1")]
        (src / "run_metadata.json").write_text(json.dumps(meta))
        self.assertIsNone(p1.load_step3(src, allow_unpinned=True)[0].get("nothing"))
        with self.assertRaises(p1.IntegrityError):
            p1.load_step3(src, allow_unpinned=False)

    def test_stops_on_package_versions_other_than_the_pins(self):
        original = p1.package_versions
        p1.package_versions = lambda: dict(p1.PINNED, numpy="0.0.1")
        try:
            self.assertIn("pins", self.refused(self.src, "pins_out", allow=False))
        finally:
            p1.package_versions = original

    def test_refuses_a_folder_with_results_and_a_folder_inside_the_input(self):
        self.assertIn("not empty", self.refused_keep(self.out))
        src = self.copy_of_source("inside_step3")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
            p1.main(["--in", str(src), "--out", str(src / "phase1"), "--allow-unpinned"])
        self.assertIn("inside", str(cm.exception))
        self.assertFalse((src / "phase1").exists())

    def refused_keep(self, out):
        before = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
            p1.main(["--in", str(self.src), "--out", str(out), "--allow-unpinned"])
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()})
        return str(cm.exception)

    def test_stops_if_counts_and_distances_disagree(self):
        src = self.copy_of_source("mismatch_step3")
        lines = (src / "distances.csv").read_text().splitlines(keepends=True)
        (src / "distances.csv").write_text("".join(lines[:-4]))            # drop one copy (its four hash rows)
        first = [i for i, line in enumerate(lines) if ",calibration," in line][:4]
        (src / "distances.csv").write_text("".join(line for i, line in enumerate(lines) if i not in first))
        meta = json.loads((src / "run_metadata.json").read_text())
        meta["outputs_sha256"]["distances.csv"] = p1.sha256_file(src / "distances.csv")   # checksum made to agree
        (src / "run_metadata.json").write_text(json.dumps(meta))
        self.assertIn("cell_counts.csv says", self.refused(src, "mismatch_out"))


if __name__ == "__main__":
    unittest.main()
