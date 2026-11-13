# Copyright (c) 2026 Jose Luis del Valle <joseluisdelvalle@gmail.com>
# Released under the MIT License (see LICENSE).
"""Step 4 of the Distance-vs-Accuracy experiment: Phase 1, the calibration half.

Protocol steps covered: 11 (typical distances), 12 (separation: Wilcoxon and AUC), 13 (thresholds at alpha
and beta; equal-error and Youden references), 14 (uncertainty: bootstrap, exact intervals, beta-binomial
check), 15 (cell check). See protocol section 7, including "Definitions pinned for Phase 1".

Reads ONLY the output folder of step 3 (P1S3_Hash_Distances):
    IN/run_metadata.json     step-3 settings (master seed), sanity checks and the SHA-256 of its outputs
    IN/distances.csv         one row per (original, cell, hash): distance in bits
    IN/reference_pairs.csv   one row per (reference pair, hash): distance between two unrelated originals
    IN/cell_counts.csv       originals per (half, cell): usable copies and not-applicable ones
The SHA-256 of the three CSV files is recomputed against step 3's run_metadata.json before anything is
read; the run stops on any mismatch. Only rows of the CALIBRATION half are used: rows of the test half are
discarded while the files are read and take no part in any result.

Writes to OUT (a new folder; the run refuses to write into a folder that already holds results):
    thresholds.json                     the Phase-1 thresholds per hash; the only file Phase 2 takes from here
    step11_summary.csv                  median, IQR, 5th and 95th percentiles: pooled, per cell, unrelated pairs
    step11_distance_counts.csv          copies at each distance 0-64 (the data behind the figures)
    step12_wilcoxon.csv                 do edits move the hash more than benign changes? (P0)
    step12_auc.csv                      how well do they separate? pooled and per editing cell (P0)
    step13_curves.csv                   F(k) and G(k) for k = 0..64
    step13_thresholds.csv               tau_high, tau_low, equal-error and Youden reference points
    step14_bootstrap.csv                mode and 95% range of each threshold over the resamples
    step14_bootstrap_distribution.csv   how many resamples gave each threshold value
    step14_betabinomial.csv             beta-binomial fit and the thresholds it gives
    step15_cells.csv                    each cell at the thresholds, with exact intervals; worst cells marked
    figures/*.png                       distributions, cumulative curves, F(k) and G(k), per hash
    run_metadata.json                   settings, versions, SHA-256 of inputs, of this script and of each output

    python3 phase1_calibration.py --in ~/DVA_hashes --out ~/DVA_phase1
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

SCRIPT_VERSION = "1.0.0"

# ---------------------------------------------------------------- protocol values (section 7)
ALPHA = 0.05                 # target false-alarm rate: benign copy flagged
BETA = 0.05                  # target miss rate: altered copy accepted
N_BITS = 64
HASHES = ("ahash", "dhash", "phash", "whash")
MIN_PER_CELL = 200           # usable originals a cell needs in EACH half; below it the cell is descriptive only
N_RESAMPLES = 2000           # bootstrap resamples of the calibration originals
BOOTSTRAP_LABEL = "phase1_bootstrap"
CI_LEVEL = 0.95
FAMILY_LEVEL = 0.05          # Bonferroni: FAMILY_LEVEL / number of hashes per Wilcoxon test
EPS = 1e-12                  # "rate <= target" is tested as rate <= target + EPS, so an exact tie counts as met

PINNED = {"numpy": "2.5.3", "scipy": "1.18.1", "matplotlib": "3.11.2"}
READ_FILES = ("distances.csv", "reference_pairs.csv", "cell_counts.csv")
STRATA = ("benign", "altering")

DEFINITIONS = {
    "data_used": "calibration-half rows only; test-half rows are discarded on reading",
    "cell_rate": "denominator = calibration originals with a usable copy (status ok) in the cell",
    "cells_in_F_and_G": f"cells with at least {MIN_PER_CELL} usable originals in each half, equal weight",
    "F(k)": "mean over included benign cells of the share of copies with distance > k",
    "G(k)": "mean over included editing cells of the share of copies with distance <= k",
    "tau_high": "smallest k with F(k) <= alpha",
    "tau_low": "largest k with G(k) <= beta; undefined when G(0) > beta",
    "decision_rule": "d <= tau_low: accept; d > tau_high: flag; otherwise escalate. With tau_low undefined: "
                     "flag above tau_high, escalate everything else",
    "equal_error_point": "k minimising |F(k) - G(k)|, smallest k on ties, for the single rule 'flag if d > k'",
    "youden_point": "k maximising 1 - F(k) - G(k), smallest k on ties",
    "bootstrap": "resamples of the calibration originals with replacement; a drawn original brings all its "
                 "copies; the same resamples serve the four hashes; each resample recomputes cell rates, F, G "
                 "and both thresholds",
    "bootstrap_summary": "mode (smallest on ties) and the 2.5th-97.5th percentile range over the resamples in "
                         "which the threshold is defined; thresholds are whole bits, so the lower bound is "
                         "rounded down and the upper bound up to an observed value",
    "exact_interval": "Clopper-Pearson, two-sided",
    "wilcoxon": "per original: mean distance of its usable edited copies minus mean distance of its benign "
                "copies (included cells); one-sided (edited greater); zero differences dropped; normal "
                "approximation with tie correction, no continuity correction",
    "auc": "probability that an edited copy lies farther from its original than a benign copy, ties one half; "
           "pooled = all edited against all benign copies of the included cells; intervals = percentiles "
           "(linear interpolation) of the same bootstrap",
    "betabinomial": "n = 64; maximum likelihood, separately for benign and edited distances, each copy weighted "
                    "by 1/(copies in its cell); thresholds recomputed on the fitted curves by the same two "
                    "definitions",
    "percentiles": "over copies, linear interpolation",
    "unrelated_pairs": "calibration reference pairs, described only (each original is in two pairs)",
}

# Figure colours: fixed per group (benign, edited, unrelated), checked for colour-vision deficiencies
COLOURS = {"benign": "#2a78d6", "altering": "#eb6834", "unrelated": "#1baf7a"}
LABELS = {"benign": "Benign copies", "altering": "Edited copies", "unrelated": "Unrelated pairs"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dddcd6"


class IntegrityError(RuntimeError):
    """A step-3 file or record does not match what step 3 recorded."""


# ---------------------------------------------------------------- helpers
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def derive_seed(master, *parts):
    """64-bit seed from SHA-256 of the master seed and the parts (same rule as steps 2 and 3)."""
    text = "|".join(str(p) for p in (master,) + parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def check_versions(found, pinned=PINNED):
    return [(k, v, found.get(k)) for k, v in pinned.items() if found.get(k) != v]


def package_versions():
    out = {}
    for name in PINNED:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def environment():
    return dict(python=sys.version, implementation=platform.python_implementation(),
                platform=platform.platform(), machine=platform.machine(), packages=package_versions())


def write_csv(path, fields, rows):
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def fnum(x, digits=6):
    """Numbers for the CSV files: blank for missing, fixed rounding for floats."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return int(x)
    return round(float(x), digits)


# ---------------------------------------------------------------- reading and checking step 3
def load_step3(in_dir, allow_unpinned=False):
    """Check step 3's records and the SHA-256 of the files this script reads. Returns (meta, checksums)."""
    for name in ("run_metadata.json",) + READ_FILES:
        if not (in_dir / name).is_file():
            raise IntegrityError(f"{in_dir / name} is missing: IN must be the output folder of step 3.")
    meta = json.loads((in_dir / "run_metadata.json").read_text())
    recorded = meta.get("outputs_sha256") or {}
    sums = {}
    for name in READ_FILES:
        sums[name] = sha256_file(in_dir / name)
        if recorded.get(name) != sums[name]:
            raise IntegrityError(f"{name}: SHA-256 differs from the one step 3 recorded in run_metadata.json.")
    sanity = meta.get("sanity") or {}
    for key in ("reference_reread_distance_zero", "hash_twice_identical"):
        if not (sanity.get(key) or {}).get("passed"):
            raise IntegrityError(f"step 3's sanity check '{key}' is not recorded as passed.")
    if meta.get("unpinned_packages") and not allow_unpinned:
        raise IntegrityError("step 3 ran with package versions other than the protocol pins.")
    if "seed" not in (meta.get("settings") or {}):
        raise IntegrityError("step 3's run_metadata.json records no master seed.")
    return meta, sums


def read_cell_counts(path):
    """Cells in catalogue order with their stratum and usable originals per half (counts only, no distances)."""
    cells, stratum, n_ok, n_orig = [], {}, {}, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            half, cell = r["half"], r["cell"]
            if half not in ("calibration", "test"):
                raise IntegrityError(f"cell_counts.csv: unknown half {half!r}.")
            if r["stratum"] not in STRATA:
                raise IntegrityError(f"cell_counts.csv: unknown stratum {r['stratum']!r} for cell {cell}.")
            if stratum.setdefault(cell, r["stratum"]) != r["stratum"]:
                raise IntegrityError(f"cell_counts.csv: cell {cell} has two strata.")
            if cell not in cells:
                cells.append(cell)
            if (half, cell) in n_ok:
                raise IntegrityError(f"cell_counts.csv: {half}/{cell} listed twice.")
            n_ok[(half, cell)] = int(r["n_ok"])
            n_orig[half] = max(n_orig.get(half, 0), int(r["n_originals"]))
    for cell in cells:
        for half in ("calibration", "test"):
            if (half, cell) not in n_ok:
                raise IntegrityError(f"cell_counts.csv: no row for {half}/{cell}.")
    return cells, stratum, n_ok, n_orig


def _id_key(s):
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def read_calibration_distances(path, cells, n_ok):
    """Distances of the calibration half as {hash: array[original, cell]}, -1 where there is no usable copy.

    Rows of the test half are counted and discarded here; none of their values is kept."""
    col = {c: j for j, c in enumerate(cells)}
    per = {h: {} for h in HASHES}
    n_cal = n_test = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["half"] != "calibration":
                if r["half"] != "test":
                    raise IntegrityError(f"distances.csv: unknown half {r['half']!r}.")
                n_test += 1
                continue
            n_cal += 1
            h, cell, iid = r["hash"], r["cell"], r["image_id"]
            if h not in per or cell not in col:
                raise IntegrityError(f"distances.csv: unknown hash or cell in row for image {iid} ({h}, {cell}).")
            d = int(r["distance_bits"])
            if not 0 <= d <= N_BITS:
                raise IntegrityError(f"distances.csv: distance {d} outside 0-{N_BITS} (image {iid}, {cell}, {h}).")
            row = per[h].setdefault(iid, {})
            if cell in row:
                raise IntegrityError(f"distances.csv: image {iid}, cell {cell}, {h} listed twice.")
            row[cell] = d
    ids = sorted(per[HASHES[0]], key=_id_key)
    if not ids:
        raise IntegrityError("distances.csv has no calibration rows.")
    dist = {}
    for h in HASHES:
        if sorted(per[h], key=_id_key) != ids:
            raise IntegrityError(f"distances.csv: the originals listed for {h} differ from those for {HASHES[0]}.")
        a = np.full((len(ids), len(cells)), -1, dtype=np.int16)
        for i, iid in enumerate(ids):
            for cell, d in per[h][iid].items():
                a[i, col[cell]] = d
        dist[h] = a
    present = dist[HASHES[0]] >= 0
    for h in HASHES[1:]:
        if not np.array_equal(dist[h] >= 0, present):
            raise IntegrityError(f"distances.csv: {h} and {HASHES[0]} do not cover the same copies.")
    for j, cell in enumerate(cells):
        if int(present[:, j].sum()) != n_ok[("calibration", cell)]:
            raise IntegrityError(f"cell {cell}: distances.csv has {int(present[:, j].sum())} calibration copies, "
                                 f"cell_counts.csv says {n_ok[('calibration', cell)]}.")
    return ids, dist, n_cal, n_test


def read_calibration_pairs(path):
    """Distances between unrelated calibration originals, as {hash: array}. Test-half pairs are discarded."""
    per = {h: {} for h in HASHES}
    n_test = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["half"] != "calibration":
                n_test += 1
                continue
            if r["hash"] not in per or r["pair_id"] in per[r["hash"]]:
                raise IntegrityError(f"reference_pairs.csv: unknown hash or repeated pair {r['pair_id']}.")
            per[r["hash"]][r["pair_id"]] = int(r["distance_bits"])
    keys = sorted(per[HASHES[0]])
    for h in HASHES:
        if sorted(per[h]) != keys:
            raise IntegrityError("reference_pairs.csv: the four hashes do not cover the same pairs.")
    return {h: np.array([per[h][k] for k in keys], dtype=np.int16) for h in HASHES}, n_test


# ---------------------------------------------------------------- statistics (pure functions)
def cell_histograms(d):
    """Copies at each distance 0..64 per cell: array[cell, 65]. d is array[original, cell], -1 = no copy."""
    out = np.zeros((d.shape[1], N_BITS + 1), dtype=np.int64)
    for j in range(d.shape[1]):
        v = d[:, j]
        out[j] = np.bincount(v[v >= 0], minlength=N_BITS + 1)
    return out


def curves(hist, benign, altering):
    """F(k) and G(k), k = 0..64, with equal weight per cell. hist is [cell, 65]; benign/altering are index lists."""
    n = hist.sum(axis=1).astype(float)
    cum = np.cumsum(hist, axis=1) / n[:, None]            # share of the cell's copies with distance <= k
    return (1.0 - cum[benign]).mean(axis=0), cum[altering].mean(axis=0)


def thresholds(f, g, alpha=ALPHA, beta=BETA):
    """(tau_high, tau_low): smallest k with F(k) <= alpha; largest k with G(k) <= beta, or None."""
    tau_high = int(np.argmax(f <= alpha + EPS))           # F(64) = 0, so one always exists
    ok = np.nonzero(g <= beta + EPS)[0]
    return tau_high, (int(ok[-1]) if ok.size else None)


def reference_points(f, g):
    """Single-threshold references: equal-error point and Youden's maximum (smallest k on ties)."""
    gap = np.abs(f - g)
    eer = int(np.argmax(gap <= gap.min() + EPS))
    j = 1.0 - f - g
    youden = int(np.argmax(j >= j.max() - EPS))
    return eer, youden


def auc_from_hist(edited, benign):
    """P(edited distance > benign distance) + 0.5 P(equal), from two histograms over 0..64."""
    e, b = np.asarray(edited, float), np.asarray(benign, float)
    below = np.concatenate([[0.0], np.cumsum(b)[:-1]])    # benign copies strictly below k
    return float((e * (below + 0.5 * b)).sum() / (e.sum() * b.sum()))


def wilcoxon_greater(diffs):
    """One-sided Wilcoxon signed-rank test (H1: differences tend to be positive).

    Zero differences are dropped; normal approximation with tie correction, no continuity correction."""
    x = np.asarray(diffs, float)
    n_all = x.size
    x = x[x != 0]
    n = x.size
    if n == 0:
        return dict(n=n_all, n_zero=n_all, n_used=0, w_plus=None, z=None, p_value=None)
    ranks = stats.rankdata(np.abs(x))
    w_plus = float(ranks[x > 0].sum())
    mean = n * (n + 1) / 4.0
    _, ties = np.unique(np.abs(x), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - float((ties ** 3 - ties).sum()) / 48.0
    z = (w_plus - mean) / math.sqrt(var) if var > 0 else float("inf") * np.sign(w_plus - mean)
    return dict(n=n_all, n_zero=n_all - n, n_used=n, w_plus=w_plus, z=float(z), p_value=float(stats.norm.sf(z)))


def clopper_pearson(k, n, level=CI_LEVEL):
    """Exact two-sided interval for k errors in n trials."""
    if n == 0:
        return None, None
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def betabinomial_logpmf(a, b):
    k = np.arange(N_BITS + 1)
    return (special.gammaln(N_BITS + 1) - special.gammaln(k + 1) - special.gammaln(N_BITS - k + 1)
            + special.betaln(k + a, N_BITS - k + b) - special.betaln(a, b))


def fit_betabinomial(weights):
    """Maximum-likelihood beta-binomial(64, a, b) for weighted counts over 0..64. Returns (a, b, log-likelihood)."""
    w = np.asarray(weights, float)
    k = np.arange(N_BITS + 1)
    tot = w.sum()
    m = float((w * k).sum() / tot) / N_BITS                       # method-of-moments start
    v = float((w * (k / N_BITS - m) ** 2).sum() / tot)
    m = min(max(m, 1e-4), 1 - 1e-4)
    binom_v = m * (1 - m) / N_BITS
    rho = min(max((v - binom_v) / (m * (1 - m) - binom_v), 1e-4), 0.99) if m * (1 - m) > binom_v else 1e-4
    s0 = 1.0 / rho - 1.0

    def nll(p):
        a, b = math.exp(p[0]), math.exp(p[1])
        return -float((w * betabinomial_logpmf(a, b)).sum())

    res = optimize.minimize(nll, [math.log(m * s0), math.log((1 - m) * s0)], method="Nelder-Mead",
                            options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000, maxfev=20000))
    return math.exp(res.x[0]), math.exp(res.x[1]), -float(res.fun)


def betabinomial_thresholds(fit_benign, fit_altering, alpha=ALPHA, beta=BETA):
    """The two threshold definitions applied to the fitted curves."""
    f = 1.0 - np.cumsum(np.exp(betabinomial_logpmf(*fit_benign)))
    g = np.cumsum(np.exp(betabinomial_logpmf(*fit_altering)))
    f[-1] = 0.0
    return thresholds(f, g, alpha, beta)


def describe(hist):
    """Summary of the copies in a histogram over 0..64 (percentiles by linear interpolation)."""
    hist = np.asarray(hist)
    n = int(hist.sum())
    if n == 0:
        return dict(n=0)
    v = np.repeat(np.arange(N_BITS + 1), hist)
    p5, q1, med, q3, p95 = np.percentile(v, [5, 25, 50, 75, 95])
    return dict(n=n, median=float(med), q1=float(q1), q3=float(q3), iqr=float(q3 - q1), p5=float(p5),
                p95=float(p95), min=int(v[0]), max=int(v[-1]), mean=float(v.mean()), share_at_0=hist[0] / n)


def resample_counts(seed, n_resamples, n):
    """How many times each of the n originals is drawn in each resample: array[resample, original]."""
    idx = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    out = np.zeros((n_resamples, n), dtype=np.float32)
    for r in range(n_resamples):
        out[r] = np.bincount(idx[r], minlength=n)
    return out


def bootstrap(dist, weights, benign, altering, alpha=ALPHA, beta=BETA, batch=250):
    """Thresholds and AUCs recomputed on every resample, for one hash.

    dist: array[original, cell] (-1 = no copy); weights: array[resample, original] from resample_counts();
    benign/altering: indices of the included cells. Returns a dict of arrays over the resamples; tau_low is -1
    where undefined."""
    n_orig, n_cells = dist.shape
    onehot = np.zeros((n_orig, n_cells * (N_BITS + 1)), dtype=np.float32)
    rows, cols = np.nonzero(dist >= 0)
    onehot[rows, cols * (N_BITS + 1) + dist[rows, cols]] = 1.0
    n_res = weights.shape[0]
    out = dict(tau_high=np.zeros(n_res, int), tau_low=np.zeros(n_res, int), auc_pooled=np.zeros(n_res),
               auc_cell=np.zeros((n_res, len(altering))), empty_cell=np.zeros(n_res, bool))
    for s in range(0, n_res, batch):
        w = weights[s:s + batch]
        hist = (w @ onehot).astype(np.float64).reshape(w.shape[0], n_cells, N_BITS + 1)
        n = hist.sum(axis=2)
        valid = n > 0
        cum = np.cumsum(hist, axis=2) / np.where(valid, n, 1.0)[:, :, None]
        vb, va = valid[:, benign], valid[:, altering]
        out["empty_cell"][s:s + batch] = ~(vb.all(axis=1) & va.all(axis=1))
        f = ((1.0 - cum[:, benign]) * vb[:, :, None]).sum(axis=1) / np.maximum(vb.sum(axis=1), 1)[:, None]
        g = (cum[:, altering] * va[:, :, None]).sum(axis=1) / np.maximum(va.sum(axis=1), 1)[:, None]
        out["tau_high"][s:s + batch] = np.argmax(f <= alpha + EPS, axis=1)
        ok = g <= beta + EPS
        last = N_BITS - np.argmax(ok[:, ::-1], axis=1)
        out["tau_low"][s:s + batch] = np.where(ok.any(axis=1), last, -1)
        b = hist[:, benign].sum(axis=1)
        below = np.concatenate([np.zeros((b.shape[0], 1)), np.cumsum(b, axis=1)[:, :-1]], axis=1) + 0.5 * b
        e = hist[:, altering]
        nb = b.sum(axis=1)
        num = np.einsum("rck,rk->rc", e, below)
        ne = e.sum(axis=2)
        out["auc_cell"][s:s + batch] = num / np.where(ne > 0, ne, 1.0) / nb[:, None]
        out["auc_pooled"][s:s + batch] = num.sum(axis=1) / (ne.sum(axis=1) * nb)
    return out


def summarise_threshold(values):
    """Mode (smallest on ties) and a whole-bit 2.5th-97.5th percentile range of the defined values."""
    v = np.asarray(values)
    v = v[v >= 0]
    if v.size == 0:
        return dict(mode=None, low=None, high=None, n_defined=0)
    counts = np.bincount(v, minlength=N_BITS + 1)
    return dict(mode=int(np.argmax(counts)), low=int(np.percentile(v, 2.5, method="lower")),
                high=int(np.percentile(v, 97.5, method="higher")), n_defined=int(v.size))


# ---------------------------------------------------------------- figures
def make_figures(out_dir, per_hash):
    """Three PNG figures per hash. One y-axis each; fixed colours per group; thresholds drawn as lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "legend.frameon": False})
    k = np.arange(N_BITS + 1)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    written = []

    def mark_thresholds(ax, r):
        """Thresholds as vertical lines between two whole distances, named in the legend."""
        ax.axvline(r["tau_high"] + 0.5, color=INK2, linewidth=1.2, linestyle="--",
                   label=f"$\\tau_{{high}}$ = {r['tau_high']} (flag above it)")
        if r["tau_low"] is not None:
            ax.axvline(r["tau_low"] + 0.5, color=INK2, linewidth=1.2, linestyle=":",
                       label=f"$\\tau_{{low}}$ = {r['tau_low']} (accept up to it)")
        else:
            ax.plot([], [], " ", label="$\\tau_{low}$ undefined")

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=150, metadata={"Software": None})
        plt.close(fig)
        written.append(f"figures/{name}")

    for h, r in per_hash.items():
        shares = {g: r["pooled"][g] / max(r["pooled"][g].sum(), 1) for g in ("benign", "altering", "unrelated")}
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for g, s in shares.items():
            ax.step(k, s, where="mid", color=COLOURS[g], linewidth=2, label=LABELS[g])
        ax.set_ylim(0, max(float(s.max()) for s in shares.values()) * 1.05)
        mark_thresholds(ax, r)
        ax.set_xlim(-0.5, N_BITS + 0.5)
        ax.set_xlabel("Distance to the original (bits changed, 0–64)")
        ax.set_ylabel("Share of copies")
        ax.set_title(f"{h}: where the distances fall (calibration half)", loc="left", fontsize=11)
        ax.legend(loc="upper right")
        save(fig, f"step11_{h}_distributions.png")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for g, s in shares.items():
            ax.step(k, np.cumsum(s), where="post", color=COLOURS[g], linewidth=2, label=LABELS[g])
        ax.set_ylim(0, 1.02)
        mark_thresholds(ax, r)
        ax.set_xlim(-0.5, N_BITS + 0.5)
        ax.set_xlabel("Distance k (bits)")
        ax.set_ylabel("Share of copies at distance k or less")
        ax.set_title(f"{h}: cumulative distributions (calibration half)", loc="left", fontsize=11)
        ax.legend(loc="lower right")
        save(fig, f"step11_{h}_cumulative.png")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.step(k, r["F"], where="post", color=COLOURS["benign"], linewidth=2,
                label="F(k): benign copies flagged (false alarms)")
        ax.step(k, r["G"], where="post", color=COLOURS["altering"], linewidth=2,
                label="G(k): edited copies accepted (misses)")
        ax.axhline(ALPHA, color=INK2, linewidth=1, linestyle="-.", label=f"target rate {ALPHA:.0%}")
        ax.set_ylim(0, 1.02)
        mark_thresholds(ax, r)
        ax.set_xlim(-0.5, N_BITS + 0.5)
        ax.set_xlabel("Threshold k (bits)")
        ax.set_ylabel("Rate, equal weight per cell")
        ax.set_title(f"{h}: error rates against the threshold (calibration half)", loc="left", fontsize=11)
        ax.legend(loc="center right")
        save(fig, f"step13_{h}_curves.png")
    return written


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Step 4: Phase 1 on the calibration half (protocol steps 11-15).")
    ap.add_argument("--in", dest="in_dir", required=True, help="step-3 output folder (distances.csv, ...)")
    ap.add_argument("--out", dest="out_dir", required=True, help="new output folder for the Phase-1 results")
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES,
                    help=f"bootstrap resamples (protocol value: {N_RESAMPLES}; other values are for rehearsals "
                         "and tests, and are recorded)")
    ap.add_argument("--min-per-cell", type=int, default=MIN_PER_CELL,
                    help=f"usable originals a cell needs in each half (protocol value: {MIN_PER_CELL}; other "
                         "values are for tests, and are recorded)")
    ap.add_argument("--no-figures", action="store_true", help="skip the PNG figures (recorded)")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="run even if package versions differ from the protocol pins (recorded in run_metadata.json)")
    a = ap.parse_args(argv)
    t0 = time.time()
    in_dir, out = Path(a.in_dir).expanduser().resolve(), Path(a.out_dir).expanduser().resolve()

    env = environment()
    diffs = check_versions(env["packages"])
    if diffs and not a.allow_unpinned:
        raise SystemExit("Error: package versions differ from the protocol pins: "
                         + "; ".join(f"{k} {f} (pinned {v})" for k, v, f in diffs)
                         + ". Use the reference environment, or --allow-unpinned for a test run.")
    print("Versions: " + ", ".join(f"{k} {v}" for k, v in env["packages"].items())
          + f"; Python {platform.python_version()} on {platform.machine()}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Error: {out} is not empty. Use a new output folder.")
    if out == in_dir or in_dir in out.parents:
        raise SystemExit("Error: OUT must not be inside the step-3 folder.")
    if a.resamples < 1 or a.min_per_cell < 1:
        raise SystemExit("Error: --resamples and --min-per-cell must be positive.")

    try:
        step3, sums = load_step3(in_dir, a.allow_unpinned)
        cells, stratum, n_ok, n_orig = read_cell_counts(in_dir / "cell_counts.csv")
        ids, dist, n_cal_rows, n_test_rows = read_calibration_distances(in_dir / "distances.csv", cells, n_ok)
        pairs, n_test_pairs = read_calibration_pairs(in_dir / "reference_pairs.csv")
    except IntegrityError as e:
        raise SystemExit(f"Error: {e} Nothing was written.")
    if len(ids) != n_orig.get("calibration"):
        raise SystemExit(f"Error: distances.csv has {len(ids)} calibration originals, cell_counts.csv says "
                         f"{n_orig.get('calibration')}. Nothing was written.")
    seed = step3["settings"]["seed"]
    boot_seed = derive_seed(seed, BOOTSTRAP_LABEL)

    # Which cells enter the averages (minimum-observations rule, from the counts of both halves)
    included = [c for c in cells if min(n_ok[("calibration", c)], n_ok[("test", c)]) >= a.min_per_cell]
    descriptive = [c for c in cells if c not in included]
    col = {c: j for j, c in enumerate(cells)}
    benign = [col[c] for c in included if stratum[c] == "benign"]
    altering = [col[c] for c in included if stratum[c] == "altering"]
    if not benign or not altering:
        raise SystemExit("Error: no benign or no editing cell meets the minimum-observations rule. "
                         "Nothing was written.")
    print(f"Step 4 (Phase 1): {len(ids)} calibration originals, {len(cells)} cells "
          f"({len(benign)} benign and {len(altering)} editing cells in the averages, "
          f"{len(descriptive)} descriptive only), {a.resamples} resamples -> {out}")
    print(f"  {n_cal_rows} calibration rows read; {n_test_rows} test-half rows discarded (their distances are never parsed)")

    weights = resample_counts(boot_seed, a.resamples, len(ids))
    level = FAMILY_LEVEL / len(HASHES)
    results, per_hash = {}, {}
    summary_rows, count_rows, wil_rows, auc_rows, curve_rows, thr_rows = [], [], [], [], [], []
    boot_rows, bdist_rows, bb_rows, cell_rows = [], [], [], []

    for h in HASHES:
        d = dist[h]
        hist = cell_histograms(d)
        n = hist.sum(axis=1)

        # ---- step 11: typical distances
        pooled = {"benign": hist[[j for j, c in enumerate(cells) if stratum[c] == "benign"]].sum(axis=0),
                  "altering": hist[[j for j, c in enumerate(cells) if stratum[c] == "altering"]].sum(axis=0),
                  "unrelated": np.bincount(pairs[h], minlength=N_BITS + 1)}
        groups = [(g, g, "all cells" if g != "unrelated" else "reference pairs", pooled[g]) for g in pooled]
        groups += [(c, stratum[c], "in averages" if c in included else "descriptive only", hist[col[c]])
                   for c in cells]
        for name, kind, note, hg in groups:
            summary_rows.append(dict(hash=h, group=name, stratum=kind, note=note,
                                     **{k: fnum(v) for k, v in describe(hg).items()}))
            cum = np.cumsum(hg) / max(hg.sum(), 1)
            count_rows += [dict(hash=h, group=name, distance_bits=k, copies=int(hg[k]), cumulative_share=fnum(cum[k]))
                           for k in range(N_BITS + 1)]

        # ---- step 13: curves, thresholds, reference points
        f, g = curves(hist, benign, altering)
        tau_high, tau_low = thresholds(f, g)
        eer, youden = reference_points(f, g)
        curve_rows += [dict(hash=h, k=k, F=fnum(f[k], 9), G=fnum(g[k], 9)) for k in range(N_BITS + 1)]
        thr_rows.append(dict(hash=h, alpha=ALPHA, beta=BETA, tau_high=tau_high, F_at_tau_high=fnum(f[tau_high], 9),
                             tau_low="undefined" if tau_low is None else tau_low,
                             G_at_tau_low=fnum(None if tau_low is None else g[tau_low], 9), G_at_0=fnum(g[0], 9),
                             single_threshold_suffices=fnum(None if tau_low is None else tau_low >= tau_high),
                             equal_error_k=eer, F_at_equal_error=fnum(f[eer], 9), G_at_equal_error=fnum(g[eer], 9),
                             youden_k=youden, F_at_youden=fnum(f[youden], 9), G_at_youden=fnum(g[youden], 9),
                             youden_J=fnum(1 - f[youden] - g[youden], 9)))

        # ---- step 14: bootstrap
        bs = bootstrap(d, weights, benign, altering)
        for which, values in (("tau_high", bs["tau_high"]), ("tau_low", bs["tau_low"])):
            s = summarise_threshold(values)
            point = tau_high if which == "tau_high" else tau_low
            boot_rows.append(dict(hash=h, threshold=which, point_estimate="undefined" if point is None else point,
                                  mode=fnum(s["mode"]), range_low=fnum(s["low"]), range_high=fnum(s["high"]),
                                  resamples=a.resamples, resamples_defined=s["n_defined"],
                                  share_undefined=fnum(1 - s["n_defined"] / a.resamples)))
            vals, cnt = np.unique(values, return_counts=True)
            bdist_rows += [dict(hash=h, threshold=which, value="undefined" if v < 0 else int(v), resamples=int(c))
                           for v, c in zip(vals, cnt)]

        # ---- step 12: separation
        alt_present = d[:, altering] >= 0
        has_alt = alt_present.any(axis=1)
        mean_alt = np.where(alt_present, d[:, altering], 0).sum(axis=1)[has_alt] / alt_present.sum(axis=1)[has_alt]
        ben_present = d[:, benign] >= 0
        has_ben = ben_present.any(axis=1)
        both = has_alt & has_ben
        mean_ben = np.where(ben_present, d[:, benign], 0).sum(axis=1)[both] / ben_present.sum(axis=1)[both]
        diff = mean_alt[has_ben[has_alt]] - mean_ben
        w = wilcoxon_greater(diff)
        wil_rows.append(dict(hash=h, originals=w["n"], zero_differences=w["n_zero"], used=w["n_used"],
                             mean_difference_bits=fnum(diff.mean()), median_difference_bits=fnum(np.median(diff)),
                             w_plus=fnum(w["w_plus"]), z=fnum(w["z"]),
                             p_value="" if w["p_value"] is None else repr(w["p_value"]), level=level,
                             significant=fnum(w["p_value"] is not None and w["p_value"] < level)))
        hb = hist[benign].sum(axis=0)
        scopes = [("pooled", hist[altering].sum(axis=0), bs["auc_pooled"])]
        scopes += [(cells[j], hist[j], bs["auc_cell"][:, i]) for i, j in enumerate(altering)]
        for scope, he, boot in scopes:
            lo, hi = np.percentile(boot, [2.5, 97.5])
            auc_rows.append(dict(hash=h, scope=scope, auc=fnum(auc_from_hist(he, hb)), ci_low=fnum(lo),
                                 ci_high=fnum(hi), edited_copies=int(he.sum()), benign_copies=int(hb.sum())))

        # ---- step 14: beta-binomial check
        fits = {}
        for kind, idx in (("benign", benign), ("altering", altering)):
            fits[kind] = fit_betabinomial((hist[idx] / n[idx, None]).sum(axis=0))
        bb_high, bb_low = betabinomial_thresholds(fits["benign"][:2], fits["altering"][:2])
        for kind, which, fit_t, emp_t in (("benign", "tau_high", bb_high, tau_high),
                                          ("altering", "tau_low", bb_low, tau_low)):
            differs = (fit_t is None) != (emp_t is None) or (fit_t is not None and abs(fit_t - emp_t) > 1)
            bb_rows.append(dict(hash=h, stratum=kind, a=fnum(fits[kind][0]), b=fnum(fits[kind][1]),
                                log_likelihood=fnum(fits[kind][2]), threshold=which,
                                fitted="undefined" if fit_t is None else fit_t,
                                empirical="undefined" if emp_t is None else emp_t,
                                differ_by_more_than_one_bit=fnum(differs)))

        # ---- steps 14-15: every cell at the thresholds, with exact intervals
        rows_h = []
        for c in cells:
            j, hc, nc = col[c], hist[col[c]], int(n[col[c]])
            above = int(hc[tau_high + 1:].sum())
            lo, hi = clopper_pearson(above, nc)
            row = dict(hash=h, cell=c, stratum=stratum[c], in_averages=fnum(c in included), usable_originals=nc,
                       tau_high=tau_high, above_tau_high=above, share_above_tau_high=fnum(above / nc if nc else None),
                       share_above_ci_low=fnum(lo), share_above_ci_high=fnum(hi),
                       at_distance_0=int(hc[0]), share_at_distance_0=fnum(hc[0] / nc if nc else None),
                       tau_low="undefined" if tau_low is None else tau_low, at_or_below_tau_low="",
                       share_at_or_below_tau_low="", share_below_ci_low="", share_below_ci_high="",
                       false_alarm_points="", worst="")
            if stratum[c] == "benign" and c in included:
                row["false_alarm_points"] = fnum(100.0 * above / nc / len(benign), 4)
            if stratum[c] == "altering" and tau_low is not None:
                below = int(hc[:tau_low + 1].sum())
                lo, hi = clopper_pearson(below, nc)
                row.update(at_or_below_tau_low=below, share_at_or_below_tau_low=fnum(below / nc if nc else None),
                           share_below_ci_low=fnum(lo), share_below_ci_high=fnum(hi))
            rows_h.append(row)
        inc_b = [r for r in rows_h if r["stratum"] == "benign" and r["in_averages"] == "yes"]
        inc_a = [r for r in rows_h if r["stratum"] == "altering" and r["in_averages"] == "yes"]
        worst_b = max(inc_b, key=lambda r: r["share_above_tau_high"])
        key_a = "share_at_distance_0" if tau_low is None else "share_at_or_below_tau_low"
        worst_a = max(inc_a, key=lambda r: r[key_a])
        worst_b["worst"] = "most false alarms"
        worst_a["worst"] = "most copies at distance 0" if tau_low is None else "most misses"
        cell_rows += rows_h

        results[h] = dict(tau_high=tau_high, tau_low=tau_low, F_at_tau_high=float(f[tau_high]),
                          G_at_tau_low=None if tau_low is None else float(g[tau_low]), G_at_0=float(g[0]),
                          worst_benign_cell=worst_b["cell"], worst_editing_cell=worst_a["cell"])
        per_hash[h] = dict(pooled=pooled, F=f, G=g, tau_high=tau_high, tau_low=tau_low)
        print(f"  {h}: tau_high = {tau_high} (F = {f[tau_high]:.4f}); tau_low = "
              + ("undefined" if tau_low is None else f"{tau_low} (G = {g[tau_low]:.4f})")
              + f"; G(0) = {g[0]:.4f}; pooled AUC = {auc_rows[-len(scopes)]['auc']}")

    # ---- write
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "step11_summary.csv": (["hash", "group", "stratum", "note", "n", "median", "q1", "q3", "iqr", "p5", "p95",
                                "min", "max", "mean", "share_at_0"], summary_rows),
        "step11_distance_counts.csv": (["hash", "group", "distance_bits", "copies", "cumulative_share"], count_rows),
        "step12_wilcoxon.csv": (list(wil_rows[0]), wil_rows),
        "step12_auc.csv": (list(auc_rows[0]), auc_rows),
        "step13_curves.csv": (["hash", "k", "F", "G"], curve_rows),
        "step13_thresholds.csv": (list(thr_rows[0]), thr_rows),
        "step14_bootstrap.csv": (list(boot_rows[0]), boot_rows),
        "step14_bootstrap_distribution.csv": (["hash", "threshold", "value", "resamples"], bdist_rows),
        "step14_betabinomial.csv": (list(bb_rows[0]), bb_rows),
        "step15_cells.csv": (list(cell_rows[0]), cell_rows),
    }
    for name, (fields, rows) in tables.items():
        write_csv(out / name, fields, rows)
    cells_record = [dict(cell=c, stratum=stratum[c], calibration=n_ok[("calibration", c)], test=n_ok[("test", c)],
                         in_averages=c in included) for c in cells]
    thr = dict(protocol=dict(alpha=ALPHA, beta=BETA, n_bits=N_BITS, min_per_cell=a.min_per_cell,
                             decision_rule=DEFINITIONS["decision_rule"]),
               source=dict(half="calibration", originals=len(ids), step3_distances_sha256=sums["distances.csv"],
                           phase1_script_version=SCRIPT_VERSION),
               cells_in_averages=included, cells_descriptive_only=descriptive,
               thresholds={h: dict(tau_high=results[h]["tau_high"], tau_low=results[h]["tau_low"]) for h in HASHES})
    (out / "thresholds.json.part").write_text(json.dumps(thr, indent=2))
    os.replace(out / "thresholds.json.part", out / "thresholds.json")
    figures = [] if a.no_figures else make_figures(out, per_hash)

    outputs = ["thresholds.json"] + list(tables) + figures
    meta = dict(
        settings=dict(script_version=SCRIPT_VERSION, in_dir=str(in_dir), out_dir=str(out), seed=seed,
                      alpha=ALPHA, beta=BETA, min_per_cell=a.min_per_cell, resamples=a.resamples,
                      bootstrap_seed=boot_seed, bootstrap_seed_derivation=f"derive_seed(master seed, '{BOOTSTRAP_LABEL}')",
                      ci_level=CI_LEVEL, wilcoxon_level=level, figures=not a.no_figures,
                      allow_unpinned=a.allow_unpinned,
                      protocol_values=a.resamples == N_RESAMPLES and a.min_per_cell == MIN_PER_CELL),
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        script_sha256=sha256_file(Path(__file__)),
        environment=env, unpinned_packages=[dict(package=k, pinned=v, found=f) for k, v, f in diffs],
        inputs=dict(step3_run_metadata_sha256=sha256_file(in_dir / "run_metadata.json"),
                    verified_sha256=sums, check="SHA-256 of each file recomputed against step 3's run_metadata.json",
                    step3_script_version=(step3.get("settings") or {}).get("script_version"),
                    step3_script_sha256=step3.get("script_sha256"),
                    calibration_originals=len(ids), calibration_rows_read=n_cal_rows,
                    test_rows_discarded=n_test_rows, calibration_reference_pairs=int(pairs[HASHES[0]].size),
                    test_reference_pair_rows_discarded=n_test_pairs),
        definitions=DEFINITIONS, cells=cells_record,
        bootstrap=dict(resamples_with_an_empty_cell=int(bs["empty_cell"].sum())),
        results=results,
        outputs_sha256={name: sha256_file(out / name) for name in outputs},
        seconds=round(time.time() - t0, 1))
    tmp = out / "run_metadata.json.part"
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, out / "run_metadata.json")
    print(f"Done: thresholds for {len(HASHES)} hashes, {len(tables)} tables, {len(figures)} figures; "
          f"{meta['seconds']} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
