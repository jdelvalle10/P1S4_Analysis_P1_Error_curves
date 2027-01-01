# Copyright (c) 2026 Jose Luis del Valle <joseluisdelvalle@gmail.com>
# Released under the MIT License (see LICENSE).
"""Offline tests of step 4 (Analysis P1, error curves; protocol v4). They use SYNTHETIC data only: no network, no images, no real data.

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

import analysis_p1_error_curves as p1  # noqa: E402
from make_step3_sample import ALTERING, BENIGN, make_pinned_sample, make_sample  # noqa: E402

N_HALF, MIN_CELL, RESAMPLES = 120, 80, 60


def run(in_dir, pinned_dir, out_dir, *extra):
    """Run the script in-process, as the command line would; returns what it printed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = p1.main(["--in", str(in_dir), "--pinned", str(pinned_dir), "--out", str(out_dir), "--allow-unpinned",
                        "--resamples", str(RESAMPLES), "--min-per-cell", str(MIN_CELL), *extra])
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
        self.assertEqual((p1.ALPHA, p1.BETA, p1.MIN_PER_CELL, p1.N_RESAMPLES, p1.N_BITS), (0.05, 0.05, 400, 2000, 64))
        self.assertEqual(p1.THEORETICAL_CEILING, 32)
        self.assertEqual(p1.HASHES, ("ahash", "dhash", "phash", "whash"))
        self.assertEqual(p1.POINTS, ("tau_high", "tau_low", "equal_error", "min_ber"))
        self.assertEqual(p1.FAMILY_LEVEL / len(p1.HASHES), 0.0125)

    def test_thresholds_by_hand(self):
        f = np.zeros(65)
        g = np.ones(65)
        f[:6] = [0.9, 0.5, 0.2, 0.08, 0.04, 0.01]          # first t with FPR <= 0.05 is 4
        g[:4] = [0.01, 0.03, 0.05, 0.2]                    # last t with FNR <= 0.05 is 2
        self.assertEqual(p1.thresholds(f, g), (4, 2))
        g[0] = 0.051                                       # FNR(0) above beta: tau_low undefined
        g[1:] = 1.0
        self.assertEqual(p1.thresholds(f, g), (4, None))
        self.assertEqual(p1.thresholds(np.zeros(65), np.zeros(65)), (0, 64))

    def test_a_rate_exactly_at_the_target_counts_as_met(self):
        d = np.array([[0]] * 19 + [[9]], dtype=np.int16)
        e = np.array([[0]] + [[30]] * 19, dtype=np.int16)
        h = p1.cell_histograms(np.hstack([d, e]))
        f, g = p1.curves(h, [0], [1])
        self.assertGreater(1 - 19 / 20, 0.05)
        self.assertEqual(p1.thresholds(f, g), (0, 29))

    def test_cells_weigh_the_same_whatever_their_size(self):
        d = np.full((100, 3), -1, dtype=np.int16)
        d[:, 0] = 0
        d[:10, 1] = 8
        d[:, 2] = 40
        f, g = p1.curves(p1.cell_histograms(d), [0, 1], [2])
        self.assertAlmostEqual(f[0], 0.5)                  # (0 + 1) / 2, not 10 / 110
        self.assertAlmostEqual(f[8], 0.0)
        pf, pg = p1.pooled_curves(p1.cell_histograms(d), [0, 1], [2])
        self.assertAlmostEqual(pf[0], 10 / 110)            # pooled by copy: the large cell dominates
        self.assertAlmostEqual(pg[39], 0.0)
        self.assertAlmostEqual(pg[40], 1.0)

    def test_originals_without_a_copy_are_not_in_the_denominator(self):
        d = np.array([[5, -1], [5, -1], [5, 0], [5, 20]], dtype=np.int16)
        f, g = p1.curves(p1.cell_histograms(d), [0], [1])
        self.assertAlmostEqual(g[0], 0.5)

    def test_reference_points(self):
        f = np.zeros(65)
        g = np.ones(65)
        f[:5] = [0.8, 0.4, 0.2, 0.1, 0.0]
        g[:5] = [0.0, 0.1, 0.2, 0.6, 0.9]
        self.assertEqual(p1.reference_points(f, g), (2, 2))   # FPR = FNR = 0.2; BER 0.2 is the minimum
        f[:3] = [0.5, 0.3, 0.3]
        g[:3] = [0.1, 0.3, 0.3]                               # ties: the smallest t wins
        self.assertEqual(p1.reference_points(f, g), (1, 0))

    def test_minimum_ber_is_youdens_maximum(self):
        rng = np.random.default_rng(9)
        for _ in range(50):
            f = np.sort(rng.random(65))[::-1]
            g = np.sort(rng.random(65))
            youden = int(np.argmax((1 - f - g) >= (1 - f - g).max() - 1e-12))
            self.assertEqual(p1.reference_points(f, g)[1], youden)

    def test_single_reference_means_against_brute_force(self):
        rng = np.random.default_rng(4)
        hx = rng.integers(0, 2 ** 63, 40, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1)
        got = p1.single_reference_means(hx)
        for i in range(40):
            brute = np.mean([bin(int(hx[i]) ^ int(hx[j])).count("1") for j in range(40) if j != i])
            self.assertAlmostEqual(got[i], brute, places=12)

    def test_auc_against_brute_force(self):
        rng = np.random.default_rng(3)
        e, b = rng.integers(0, 30, 200), rng.integers(0, 12, 300)
        brute = np.mean([(x > y) + 0.5 * (x == y) for x in e for y in b])
        self.assertAlmostEqual(p1.auc_from_hist(hist(e), hist(b)), brute, places=12)

    def test_wilcoxon_against_scipy(self):
        rng = np.random.default_rng(5)
        x = np.round(rng.normal(0.4, 2.0, 400), 1)
        mine = p1.wilcoxon_greater(x)
        ref = stats.wilcoxon(x, zero_method="wilcox", correction=False, alternative="greater", method="asymptotic")
        self.assertAlmostEqual(mine["w_plus"], float(ref.statistic), places=9)
        self.assertAlmostEqual(mine["p_value"], float(ref.pvalue), places=12)
        self.assertIsNone(p1.wilcoxon_greater(np.zeros(5))["p_value"])

    def test_clopper_pearson(self):
        ref = stats.binomtest(10, 200).proportion_ci(0.95, method="exact")
        lo, hi = p1.clopper_pearson(10, 200)
        self.assertAlmostEqual(lo, ref.low, places=12)
        self.assertAlmostEqual(hi, ref.high, places=12)
        self.assertEqual(p1.clopper_pearson(0, 50)[0], 0.0)
        self.assertEqual(p1.clopper_pearson(50, 50)[1], 1.0)

    def test_betabinomial_fit_recovers_known_parameters(self):
        pmf = np.exp(p1.betabinomial_logpmf(2.0, 30.0))
        np.testing.assert_allclose(pmf, stats.betabinom.pmf(np.arange(65), 64, 2.0, 30.0), rtol=1e-10)
        a, b, _ = p1.fit_betabinomial(pmf)
        self.assertAlmostEqual(a, 2.0, places=3)
        self.assertAlmostEqual(b, 30.0, places=2)

    def test_describe_and_point_summary(self):
        d = p1.describe(hist([0, 0, 1, 2, 10]))
        self.assertEqual((d["n"], d["median"], d["min"], d["max"]), (5, 1.0, 0, 10))
        s = p1.summarise_point([5] * 50 + [6] * 50 + [-1] * 10)
        self.assertEqual((s["mode"], s["low"], s["high"], s["n_defined"]), (5, 5, 6, 100))
        self.assertEqual(p1.summarise_point([-1, -1])["mode"], None)

    def test_hamming_and_column_letters(self):
        self.assertEqual(p1.hamming_hex("0000000000000000", "ffffffffffffffff"), 64)
        self.assertEqual(p1.hamming_hex("00000000000000f0", "0000000000000010"), 3)
        self.assertEqual([p1._col(j) for j in (0, 12, 25, 26)], ["A", "M", "Z", "AA"])

    def test_version_check(self):
        self.assertEqual(p1.check_versions(dict(p1.PINNED)), [])
        self.assertEqual(p1.check_versions(dict(p1.PINNED, numpy="0.0")), [("numpy", p1.PINNED["numpy"], "0.0")])
        # SciPy is detected at run time and recorded, never hard-pinned: a wrong SciPy is not a pin mismatch.
        self.assertNotIn("scipy", p1.PINNED)
        self.assertIn("scipy", p1.RECORDED)
        self.assertEqual(p1.check_versions(dict(p1.PINNED, scipy="0.0")), [])


class Bootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        n = 90
        d = np.empty((n, 5), dtype=np.int16)
        d[:, 0] = rng.binomial(64, 0.02, n)
        d[:, 1] = rng.binomial(64, 0.06, n)
        d[:, 2] = np.where(rng.random(n) < 0.03, 0, rng.binomial(64, 0.3, n))
        d[:, 3] = np.where(rng.random(n) < 0.5, -1, rng.binomial(64, 0.2, n))
        d[:, 4] = 64
        cls.d, cls.benign, cls.altering = d, [0, 1], [2, 3]
        cls.w = p1.resample_counts(123, 40, n)

    def test_resamples_are_draws_with_replacement_and_repeatable(self):
        self.assertTrue((self.w.sum(axis=1) == 90).all())
        np.testing.assert_array_equal(self.w, p1.resample_counts(123, 40, 90))

    def test_matches_a_slow_reference_and_does_not_depend_on_the_batch(self):
        fast = p1.bootstrap(self.d, self.w, self.benign, self.altering)
        other = p1.bootstrap(self.d, self.w, self.benign, self.altering, batch=7)
        for key in fast:
            np.testing.assert_allclose(fast[key], other[key], rtol=0, atol=1e-6)
        for r in range(self.w.shape[0]):
            drawn = np.repeat(np.arange(90), self.w[r].astype(int))
            h = p1.cell_histograms(self.d[drawn])
            f, g = p1.curves(h, self.benign, self.altering)
            np.testing.assert_allclose(fast["FPR"][r], f, atol=1e-9)
            np.testing.assert_allclose(fast["FNR"][r], g, atol=1e-9)
            np.testing.assert_allclose(fast["cum"][r], np.cumsum(h, axis=1) / h.sum(axis=1)[:, None], atol=1e-6)
            tau_high, tau_low = p1.thresholds(f, g)
            eer, mb = p1.reference_points(f, g)
            self.assertEqual(fast["tau_high"][r], tau_high)
            self.assertEqual(fast["tau_low"][r], -1 if tau_low is None else tau_low)
            self.assertEqual((fast["equal_error"][r], fast["min_ber"][r]), (eer, mb))
            hb = h[self.benign].sum(axis=0)
            self.assertAlmostEqual(fast["auc_pooled"][r], p1.auc_from_hist(h[self.altering].sum(axis=0), hb), places=10)

    def test_weights_of_one_give_the_point_estimate(self):
        b = p1.bootstrap(self.d, np.ones((1, 90), dtype=np.float32), self.benign, self.altering)
        f, g = p1.curves(p1.cell_histograms(self.d), self.benign, self.altering)
        np.testing.assert_allclose(b["FPR"][0], f, atol=1e-12)
        self.assertEqual(b["tau_high"][0], p1.thresholds(f, g)[0])


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="p1s4_test_"))
        cls.src = make_sample(cls.tmp / "step3", N_HALF, seed=7)
        cls.pin = make_pinned_sample(cls.tmp / "pinned", cls.src)
        cls.out = cls.tmp / "out"
        cls.printed = run(cls.src, cls.pin, cls.out)
        cls.meta = json.loads((cls.out / "run_metadata.json").read_text())
        cls.refp = json.loads((cls.out / "reference_points.json").read_text())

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
        self.assertEqual(m["script_sha256"], p1.sha256_file(HERE.parent / "analysis_p1_error_curves.py"))
        self.assertEqual(m["settings"]["seed"], 20261029)
        self.assertEqual(m["settings"]["bootstrap_seed"], 6748762009675199344)
        self.assertFalse(m["settings"]["protocol_values"])
        for name in p1.STEP3_FILES:
            self.assertEqual(m["inputs"]["step3"]["verified_sha256"][name], p1.sha256_file(self.src / name))
        for name in p1.PINNED_FILES:
            self.assertEqual(m["inputs"]["step3b"]["verified_sha256"][name], p1.sha256_file(self.pin / name))
        self.assertEqual(m["inputs"]["originals"], 2 * N_HALF)
        self.assertEqual(m["inputs"]["originals_by_step2_label"], {"calibration": N_HALF, "test": N_HALF})
        self.assertEqual(m["inputs"]["reference_pairs"], 2 * N_HALF)
        self.assertIn("every original", m["definitions"]["data_used"])

    def test_reference_points_file(self):
        t = self.refp
        self.assertEqual(set(t["reference_points"]), set(p1.HASHES))
        self.assertEqual(t["source"]["originals"], 2 * N_HALF)
        self.assertEqual(sorted(t["cells_in_averages"] + t["cells_descriptive_only"]), sorted(BENIGN + ALTERING))
        for h in p1.HASHES:
            self.assertEqual(set(t["reference_points"][h]), set(p1.POINTS))

    # ---- the numbers, recomputed here from the CSV with plain Python, over BOTH halves
    def test_error_curves_recomputed_independently(self):
        included = set(self.refp["cells_in_averages"])
        per = {}
        for r in rows(self.src / "distances.csv"):
            if r["cell"] in included:
                per.setdefault((r["hash"], r["stratum"], r["cell"]), []).append(int(r["distance_bits"]))
        curve = {(r["hash"], int(r["t"])): r for r in rows(self.out / "step13_error_curves.csv")}
        for h in p1.HASHES:
            ben = [v for (hh, s, _), v in per.items() if hh == h and s == "benign"]
            alt = [v for (hh, s, _), v in per.items() if hh == h and s == "altering"]
            self.assertEqual(sum(len(v) for v in ben) + sum(len(v) for v in alt),
                             sum(1 for r in rows(self.src / "distances.csv") if r["hash"] == h and r["cell"] in included))
            F = [sum(sum(d > t for d in v) / len(v) for v in ben) / len(ben) for t in range(65)]
            G = [sum(sum(d <= t for d in v) / len(v) for v in alt) / len(alt) for t in range(65)]
            allb = [d for v in ben for d in v]
            for t in range(65):
                c = curve[(h, t)]
                self.assertAlmostEqual(float(c["FPR"]), F[t], places=8)
                self.assertAlmostEqual(float(c["FNR"]), G[t], places=8)
                self.assertAlmostEqual(float(c["BER"]), (F[t] + G[t]) / 2, places=8)
                self.assertAlmostEqual(float(c["FPR_pooled_copies"]), sum(d > t for d in allb) / len(allb), places=8)
                for m in ("FPR", "FNR", "BER"):
                    self.assertLessEqual(float(c[f"{m}_ci_low"]), float(c[f"{m}_ci_high"]) + 1e-12)
            pts = {r["point"]: r for r in rows(self.out / "step13_reference_points.csv") if r["hash"] == h}
            tau_high = min(t for t in range(65) if F[t] <= 0.05 + 1e-12)
            lows = [t for t in range(65) if G[t] <= 0.05 + 1e-12]
            ber = [(F[t] + G[t]) / 2 for t in range(65)]
            gap = [abs(F[t] - G[t]) for t in range(65)]
            self.assertEqual(int(pts["tau_high"]["t"]), tau_high)
            self.assertEqual(pts["tau_low"]["t"], str(max(lows)) if lows else "undefined")
            self.assertEqual(int(pts["min_ber"]["t"]), min(t for t in range(65) if ber[t] <= min(ber) + 1e-12))
            self.assertEqual(int(pts["equal_error"]["t"]), min(t for t in range(65) if gap[t] <= min(gap) + 1e-12))
            self.assertEqual(self.refp["reference_points"][h]["tau_high"], tau_high)

    def test_cell_curves_agree_with_the_pooled_curves(self):
        cc = rows(self.out / "step13_cell_curves.csv")
        self.assertEqual(len(cc), 4 * 39 * 65)
        curve = {(r["hash"], int(r["t"])): r for r in rows(self.out / "step13_error_curves.csv")}
        for h in p1.HASHES:
            for t in (0, 3, 10):
                mine = [r for r in cc if r["hash"] == h and int(r["t"]) == t and r["in_averages"] == "yes"]
                fpr = np.mean([float(r["rate"]) for r in mine if r["measure"] == "FPR"])
                fnr = np.mean([float(r["rate"]) for r in mine if r["measure"] == "FNR"])
                self.assertAlmostEqual(fpr, float(curve[(h, t)]["FPR"]), places=7)
                self.assertAlmostEqual(fnr, float(curve[(h, t)]["FNR"]), places=7)
                for r in mine:
                    self.assertAlmostEqual(int(r["errors"]) / int(r["usable_originals"]), float(r["rate"]), places=7)
                    self.assertLessEqual(float(r["ci_low"]), float(r["ci_high"]) + 1e-9)

    def test_cell_table_at_the_thresholds(self):
        cells = rows(self.out / "step15_cells.csv")
        self.assertEqual(len(cells), 4 * 39)
        pts = {(r["hash"], r["point"]): r for r in rows(self.out / "step13_reference_points.csv")}
        for h in p1.HASHES:
            mine = [r for r in cells if r["hash"] == h and r["in_averages"] == "yes"]
            ben = [r for r in mine if r["stratum"] == "benign"]
            self.assertAlmostEqual(np.mean([int(r["above_tau_high"]) / int(r["usable_originals"]) for r in ben]),
                                   float(pts[(h, "tau_high")]["FPR"]), places=8)
            for r in mine:
                lo, hi = stats.binomtest(int(r["above_tau_high"]), int(r["usable_originals"])).proportion_ci(0.95, "exact")
                self.assertAlmostEqual(float(r["share_above_ci_low"]), lo, places=5)
            self.assertEqual(len([r for r in cells if r["hash"] == h and r["worst"]]), 2)

    def test_summary_includes_both_halves_pairs_and_the_pinned_photograph(self):
        s = {(r["hash"], r["group"]): r for r in rows(self.out / "step11_summary.csv")}
        counts = {}
        for r in rows(self.src / "cell_counts.csv"):
            counts[r["cell"]] = counts.get(r["cell"], 0) + int(r["n_ok"])
        for h in p1.HASHES:
            self.assertEqual(int(s[(h, "benign")]["n"]), sum(counts[c] for c in BENIGN))
            self.assertEqual(int(s[(h, "altering")]["n"]), sum(counts[c] for c in ALTERING))
            self.assertEqual(int(s[(h, "unrelated")]["n"]), 2 * N_HALF)
            self.assertEqual(int(s[(h, "pinned")]["n"]), 2 * N_HALF)
            pin = [int(r["distance_bits"]) for r in rows(self.pin / "pinned_distances.csv") if r["hash"] == h]
            self.assertAlmostEqual(float(s[(h, "pinned")]["mean"]), np.mean(pin), places=5)
        self.assertEqual(len(rows(self.out / "step11_distance_counts.csv")), 4 * (4 + 39) * 65)

    def test_ceiling_table(self):
        c = {(r["hash"], r["line"]): r for r in rows(self.out / "step11_ceiling.csv")}
        hashes = [r for r in rows(self.src / "hashes.csv") if r["item"] == "original"]
        for h in p1.HASHES:
            self.assertEqual(float(c[(h, "theoretical")]["value_bits"]), 32.0)
            pairs = [int(r["distance_bits"]) for r in rows(self.src / "reference_pairs.csv") if r["hash"] == h]
            self.assertAlmostEqual(float(c[(h, "unrelated_pairs")]["mean"]), np.mean(pairs), places=5)
            hx = [int(r[h], 16) for r in hashes]
            means = [np.mean([bin(a ^ b).count("1") for j, b in enumerate(hx) if j != i]) for i, a in enumerate(hx)]
            self.assertAlmostEqual(float(c[(h, "single_reference_spread")]["median"]), float(np.median(means)), places=5)
            self.assertEqual(int(c[(h, "single_reference_spread")]["n"]), 2 * N_HALF)

    def test_ceiling_by_original_table(self):
        t = rows(self.out / "step11a_ceiling_by_original.csv")
        self.assertEqual(list(t[0]), p1.CEILING_TABLE_FIELDS)
        self.assertEqual(p1.CEILING_TABLE_FIELDS[:5], ["image_id", "original_phash", "original_ahash",
                                                       "original_whash", "original_dhash"])
        originals = {r["image_id"]: r for r in rows(self.src / "hashes.csv") if r["item"] == "original"}
        ref = rows(self.pin / "pinned_reference.csv")[0]
        pinned = {(r["image_id"], r["hash"]): int(r["distance_bits"]) for r in rows(self.pin / "pinned_distances.csv")}
        self.assertEqual([r["image_id"] for r in t], sorted(originals, key=int))
        for r in t:
            for h in p1.HASHES:
                self.assertEqual(r[f"original_{h}"], originals[r["image_id"]][h])
                self.assertEqual(r[f"reference_{h}"], ref[h])
                d = int(r[f"distance_{h}_bits"])
                self.assertEqual(d, pinned[(r["image_id"], h)])
                self.assertEqual(d, bin(int(ref[h], 16) ^ int(originals[r["image_id"]][h], 16)).count("1"))

    def test_ceiling_by_original_workbook(self):
        import re
        import zipfile
        path = self.out / "step11a_ceiling_by_original.xlsx"
        with zipfile.ZipFile(path) as z:
            self.assertIsNone(z.testzip())
            sheet = z.read("xl/worksheets/sheet1.xml").decode()
            for part in ("[Content_Types].xml", "_rels/.rels", "xl/workbook.xml", "xl/styles.xml"):
                self.assertIn(part, z.namelist())
        t = rows(self.out / "step11a_ceiling_by_original.csv")
        self.assertEqual(len(re.findall(r"<row ", sheet)), len(t) + 2)
        self.assertIn("COCO 999999", sheet)
        # every value of the CSV table appears in its row of the sheet, hashes as text (leading zeros kept)
        for k, r in enumerate(t, 3):
            row = re.search(rf'<row r="{k}">(.*?)</row>', sheet).group(1)
            texts = re.findall(r"<t>([^<]*)</t>", row)
            nums = re.findall(r"<v>([^<]*)</v>", row)
            self.assertEqual(texts, [r[f] for f in p1.CEILING_TABLE_FIELDS[1:9]])
            self.assertEqual(nums, [r[f] for f in [p1.CEILING_TABLE_FIELDS[0]] + p1.CEILING_TABLE_FIELDS[9:]])
        try:
            import openpyxl
        except ImportError:
            return                           # not a pinned package; the checks above do not need it
        ws = openpyxl.load_workbook(path).active
        self.assertEqual(ws.max_row, len(t) + 2)
        self.assertEqual(ws["B3"].value, t[0]["original_phash"])
        self.assertEqual(ws["J3"].value, int(t[0]["distance_phash_bits"]))

    def test_separation_tables(self):
        w = rows(self.out / "step12_wilcoxon.csv")
        for r in w:
            self.assertEqual(int(r["originals"]), 2 * N_HALF)
            self.assertEqual(r["significant"], "yes")
        for r in rows(self.out / "step12_auc.csv"):
            self.assertLessEqual(float(r["ci_low"]), float(r["ci_high"]))

    def test_bootstrap_tables(self):
        b = rows(self.out / "step14_bootstrap.csv")
        self.assertEqual(len(b), 4 * 4)
        dist = rows(self.out / "step14_bootstrap_distribution.csv")
        for r in b:
            total = sum(int(x["resamples"]) for x in dist if (x["hash"], x["point"]) == (r["hash"], r["point"]))
            self.assertEqual(total, RESAMPLES)
            if r["mode"] != "":
                self.assertLessEqual(int(r["range_low"]), int(r["mode"]))
                self.assertLessEqual(int(r["mode"]), int(r["range_high"]))
        self.assertEqual(len(rows(self.out / "step14_betabinomial.csv")), 8)

    # ---- behaviour
    def test_same_input_gives_the_same_files(self):
        again = self.fresh("again")
        run(self.src, self.pin, again)
        self.assertEqual(json.loads((again / "run_metadata.json").read_text())["outputs_sha256"],
                         self.meta["outputs_sha256"])

    def test_both_halves_are_used(self):
        shifted = make_sample(self.fresh("shifted_step3"), N_HALF, seed=7, shift_test=True)
        self.assertEqual((shifted / "cell_counts.csv").read_bytes(), (self.src / "cell_counts.csv").read_bytes())
        out = self.fresh("shifted_out")
        run(shifted, make_pinned_sample(self.fresh("shifted_pin"), shifted), out, "--no-figures")
        self.assertNotEqual((out / "step13_error_curves.csv").read_bytes(),
                            (self.out / "step13_error_curves.csv").read_bytes())

    def test_the_minimum_applies_to_the_whole_set(self):
        # removal_a20: few TEST copies, but enough in the whole set -> included; then raise the minimum -> left out
        src = make_sample(self.fresh("small_step3"), N_HALF, seed=7, test_availability={"removal_a20": 0.1})
        pin = make_pinned_sample(self.fresh("small_pin"), src)
        total = sum(int(r["n_ok"]) for r in rows(src / "cell_counts.csv") if r["cell"] == "removal_a20")
        out = self.fresh("small_out")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            p1.main(["--in", str(src), "--pinned", str(pin), "--out", str(out), "--allow-unpinned", "--resamples", "20",
                     "--min-per-cell", str(total), "--no-figures"])
        self.assertIn("removal_a20", json.loads((out / "reference_points.json").read_text())["cells_in_averages"])
        out = self.fresh("small_out2")
        with contextlib.redirect_stdout(buf):
            p1.main(["--in", str(src), "--pinned", str(pin), "--out", str(out), "--allow-unpinned", "--resamples", "20",
                     "--min-per-cell", str(total + 1), "--no-figures"])
        refp = json.loads((out / "reference_points.json").read_text())
        self.assertIn("removal_a20", refp["cells_descriptive_only"])
        cell = {(r["hash"], r["cell"]): r for r in rows(out / "step15_cells.csv")}
        self.assertEqual(cell[("ahash", "removal_a20")]["in_averages"], "no")
        self.assertGreater(int(cell[("ahash", "removal_a20")]["usable_originals"]), 0)

    def test_tau_low_is_reported_when_it_exists(self):
        src = make_sample(self.fresh("clean_step3"), N_HALF, seed=7, zero_share=(0, 0, 0, 0, 0))
        out = self.fresh("clean_out")
        run(src, make_pinned_sample(self.fresh("clean_pin"), src), out, "--no-figures")
        self.assertFalse((out / "figures").exists())
        refp = json.loads((out / "reference_points.json").read_text())
        for h in p1.HASHES:
            self.assertIsInstance(refp["reference_points"][h]["tau_low"], int)

    # ---- refusals: nothing is written
    def refused(self, src, pin, name, *extra, allow=True):
        out = self.fresh(name)
        argv = ["--in", str(src), "--pinned", str(pin), "--out", str(out), "--resamples", "5",
                "--min-per-cell", str(MIN_CELL), *extra]
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
            p1.main(argv + (["--allow-unpinned"] if allow else []))
        self.assertFalse(out.exists() and any(out.iterdir()))
        return str(cm.exception)

    def copy_of(self, path, name):
        dest = self.fresh(name)
        shutil.copytree(path, dest)
        return dest

    def test_stops_if_a_step3_file_changed(self):
        for name in p1.STEP3_FILES:
            src = self.copy_of(self.src, "tampered_step3")
            with open(src / name, "a") as f:
                f.write("\n")
            self.assertIn("SHA-256", self.refused(src, self.pin, "tampered_out"))

    def test_stops_if_the_pinned_file_changed_or_came_from_another_step3_run(self):
        pin = self.copy_of(self.pin, "tampered_pin")
        with open(pin / "pinned_distances.csv", "a") as f:
            f.write("\n")
        self.assertIn("SHA-256", self.refused(self.src, pin, "tampered_pin_out"))
        other = make_sample(self.fresh("other_step3"), N_HALF, seed=8)
        self.assertIn("another step-3 run", self.refused(self.src, make_pinned_sample(self.fresh("other_pin"), other),
                                                         "other_out"))
        failed = make_pinned_sample(self.fresh("failed_pin"), self.src, checks_passed=False)
        self.assertIn("checks", self.refused(self.src, failed, "failed_out"))

    def test_stops_if_the_pinned_hashes_disagree_with_the_distances(self):
        pin = self.copy_of(self.pin, "wrong_ref_pin")
        ref = rows(pin / "pinned_reference.csv")
        ref[0]["phash"] = format(int(ref[0]["phash"], 16) ^ 1, "016x")      # one bit changed
        with open(pin / "pinned_reference.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ref[0]))
            w.writeheader()
            w.writerows(ref)
        meta = json.loads((pin / "run_metadata.json").read_text())
        meta["outputs_sha256"]["pinned_reference.csv"] = p1.sha256_file(pin / "pinned_reference.csv")
        (pin / "run_metadata.json").write_text(json.dumps(meta))
        self.assertIn("differs from the one computed", self.refused(self.src, pin, "wrong_ref_out"))
        pin = self.copy_of(self.pin, "tampered_ref_pin")
        with open(pin / "pinned_reference.csv", "a") as f:
            f.write("\n")
        self.assertIn("SHA-256", self.refused(self.src, pin, "tampered_ref_out"))

    def test_stops_if_an_input_file_is_missing(self):
        src = self.copy_of(self.src, "missing_step3")
        (src / "hashes.csv").unlink()
        self.assertIn("missing", self.refused(src, self.pin, "missing_out"))
        pin = self.copy_of(self.pin, "missing_pin")
        (pin / "pinned_distances.csv").unlink()
        self.assertIn("missing", self.refused(self.src, pin, "missing_out"))

    def test_stops_if_step3_sanity_check_failed(self):
        src = make_sample(self.fresh("insane_step3"), 30, seed=7, sanity_passed=False)
        self.assertIn("sanity", self.refused(src, make_pinned_sample(self.fresh("insane_pin"), src), "insane_out"))

    def test_stops_if_an_input_ran_unpinned_unless_allowed(self):
        src = self.copy_of(self.src, "unpinned_step3")
        meta = json.loads((src / "run_metadata.json").read_text())
        meta["unpinned_packages"] = [dict(package="ImageHash", pinned="4.3.2", found="4.3.1")]
        (src / "run_metadata.json").write_text(json.dumps(meta))
        p1.load_step3(src, allow_unpinned=True)
        with self.assertRaises(p1.IntegrityError):
            p1.load_step3(src, allow_unpinned=False)
        pin = self.copy_of(self.pin, "unpinned_pin")
        meta = json.loads((pin / "run_metadata.json").read_text())
        meta["versions_differing_from_step3"] = [dict(package="numpy", step3="2.5.3", found="2.5.2")]
        (pin / "run_metadata.json").write_text(json.dumps(meta))
        sha = p1.sha256_file(self.src / "hashes.csv")
        p1.load_pinned(pin, sha, allow_unpinned=True)
        with self.assertRaises(p1.IntegrityError):
            p1.load_pinned(pin, sha, allow_unpinned=False)

    def test_stops_on_package_versions_other_than_the_pins(self):
        original = p1.package_versions
        p1.package_versions = lambda: dict(p1.PINNED, numpy="0.0.1")
        try:
            self.assertIn("pins", self.refused(self.src, self.pin, "pins_out", allow=False))
        finally:
            p1.package_versions = original

    def test_refuses_a_folder_with_results_and_a_folder_inside_an_input(self):
        before = {p: p.stat().st_mtime_ns for p in self.out.rglob("*") if p.is_file()}
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
            p1.main(["--in", str(self.src), "--pinned", str(self.pin), "--out", str(self.out), "--allow-unpinned"])
        self.assertIn("not empty", str(cm.exception))
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.out.rglob("*") if p.is_file()})
        for inside in (self.src / "analysis_p1", self.pin / "analysis_p1"):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
                p1.main(["--in", str(self.src), "--pinned", str(self.pin), "--out", str(inside), "--allow-unpinned"])
            self.assertIn("inside", str(cm.exception))
            self.assertFalse(inside.exists())

    def test_stops_if_counts_and_distances_disagree(self):
        src = self.copy_of(self.src, "mismatch_step3")
        lines = (src / "distances.csv").read_text().splitlines(keepends=True)
        (src / "distances.csv").write_text("".join(lines[:1] + lines[5:]))     # drop one copy (its four hash rows)
        meta = json.loads((src / "run_metadata.json").read_text())
        meta["outputs_sha256"]["distances.csv"] = p1.sha256_file(src / "distances.csv")
        (src / "run_metadata.json").write_text(json.dumps(meta))
        self.assertIn("cell_counts.csv says", self.refused(src, self.pin, "mismatch_out"))


if __name__ == "__main__":
    unittest.main()
