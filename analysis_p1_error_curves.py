# Copyright (c) 2026 Jose Luis del Valle <joseluisdelvalle@gmail.com>
# Released under the MIT License (see LICENSE).
"""Step 4 of the Distance-vs-Accuracy experiment: Analysis P1, error curves, on all originals (protocol v4).

Protocol steps covered: 11 (typical distances; axis ceiling), 12 (separation: Wilcoxon and AUC), 13 (error
curves FPR(t), FNR(t), BER(t) and the reference points on them), 14 (uncertainty: bootstrap, exact intervals,
beta-binomial check), 15 (cell check). See protocol v4, section 7.

Every original is used: the calibration/test labels that step 2 assigned are read and recorded, but they play
no part in any result.

Reads two inputs, and nothing else:
    --in      the output folder of step 3 (P1S3_Hash_Distances):
                run_metadata.json     settings (master seed), sanity checks, SHA-256 of its outputs
                distances.csv         one row per (original, cell, hash): distance in bits
                reference_pairs.csv   one row per (reference pair, hash): distance between two unrelated originals
                cell_counts.csv       originals per (half, cell): usable copies and not-applicable ones
                hashes.csv            the originals' hashes (for the spread of a single-photograph reference)
    --pinned  the output folder of step 3b (P1S3b_Pinned_Reference):
                run_metadata.json     its checks and the SHA-256 of step 3's hashes.csv it used
                pinned_distances.csv  one row per (original, hash): distance to the pinned photograph
                pinned_reference.csv  the pinned photograph's COCO record and its four hashes
The SHA-256 of every file read is recomputed against the record of the step that wrote it, and step 3b must
have used the same step-3 run; the run stops on any mismatch.

Writes to OUT (a new folder; the run refuses to write into a folder that already holds results):
    reference_points.json               the reference points per hash (tau_high, tau_low, equal-error, minimum BER)
    step11_summary.csv                  median, IQR, 5th and 95th percentiles: pooled, per cell, unrelated
                                        pairs, pinned photograph
    step11_distance_counts.csv          copies at each distance 0-64 (the data behind the figures)
    step11_ceiling.csv                  the axis ceiling: 32 bits, unrelated pairs, pinned photograph and its spread
    step11a_ceiling_by_original.csv     one row per original: its four hashes, the pinned photograph's four hashes
                                        and the four distances between them (added in 2.1.0)
    step11a_ceiling_by_original.xlsx    the same table as an Excel workbook (written with the standard library)
    step12_wilcoxon.csv                 do edits move the hash more than benign changes? (P0)
    step12_auc.csv                      how well do they separate? pooled and per editing cell (P0)
    step13_error_curves.csv             FPR(t), FNR(t), BER(t), t = 0..64, equal weight per cell, 95% intervals;
                                        pooled-by-copy shares alongside
    step13_cell_curves.csv              each cell's error rate at every t, with 95% intervals
    step13_reference_points.csv         tau_high, tau_low, equal-error and minimum-BER points with FPR, FNR, BER
    step14_bootstrap.csv                mode and 95% range of each reference point over the resamples
    step14_bootstrap_distribution.csv   how many resamples gave each value
    step14_betabinomial.csv             beta-binomial fit and the thresholds it gives
    step15_cells.csv                    each cell at tau_high and tau_low, with exact intervals; worst cells marked
    figures/*.png                       distributions, cumulative curves, error curves, per hash
    run_metadata.json                   settings, versions, SHA-256 of inputs, of this script and of each output

    python3 analysis_p1_error_curves.py --in ~/DVA_hashes --pinned ~/DVA_pinned --out ~/DVA_analysis_p1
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

SCRIPT_VERSION = "2.1.0"

# ---------------------------------------------------------------- protocol values (section 7)
ALPHA = 0.05                 # reference false positive rate (benign copy flagged), for tau_high
BETA = 0.05                  # reference false negative rate (altered copy accepted), for tau_low
N_BITS = 64
THEORETICAL_CEILING = N_BITS / 2   # expected distance to a uniformly random 64-bit reference
HASHES = ("ahash", "dhash", "phash", "whash")
MIN_PER_CELL = 400           # usable originals a cell needs in the whole set; below it the cell is descriptive only
N_RESAMPLES = 2000           # bootstrap resamples of all the originals
BOOTSTRAP_LABEL = "phase1_bootstrap"     # pinned in protocol section 7 (13 Nov 2026); kept as named then
CI_LEVEL = 0.95
FAMILY_LEVEL = 0.05          # Bonferroni: FAMILY_LEVEL / number of hashes per Wilcoxon test
EPS = 1e-12                  # "rate <= target" is tested as rate <= target + EPS, so an exact tie counts as met

# SciPy is detected at run time and recorded, never hard-pinned: step 3 leaves SciPy unpinned, so this
# step records the version it used without refusing to run on another.
PINNED = {"numpy": "2.5.3", "matplotlib": "3.11.2"}
RECORDED = tuple(PINNED) + ("scipy",)
STEP3_FILES = ("distances.csv", "reference_pairs.csv", "cell_counts.csv", "hashes.csv")
PINNED_FILES = ("pinned_distances.csv", "pinned_reference.csv")
STRATA = ("benign", "altering")
HALVES = ("calibration", "test")
POINTS = ("tau_high", "tau_low", "equal_error", "min_ber")

DEFINITIONS = {
    "data_used": "every original (both step-2 labels); the calibration/test labels take no part in any result",
    "positive": "an altered copy; decision rule for the curves: flag as altered if d > t",
    "cell_rate": "denominator = originals with a usable copy (status ok) in the cell",
    "cells_in_averages": f"cells with at least {MIN_PER_CELL} usable originals in the whole set, equal weight",
    "FPR(t)": "mean over included benign cells of the share of copies with distance > t (false positive rate)",
    "FNR(t)": "mean over included editing cells of the share of copies with distance <= t (false negative rate)",
    "BER(t)": "(FPR(t) + FNR(t)) / 2, balanced error rate; a neutral summary that weighs both errors equally",
    "pooled_by_copy": "the same shares over all copies of the included cells taken together (no equal weight); "
                      "reported alongside, not used for the reference points",
    "tau_high": "smallest t with FPR(t) <= alpha",
    "tau_low": "largest t with FNR(t) <= beta; undefined when FNR(0) > beta",
    "equal_error": "t minimising |FPR(t) - FNR(t)|, smallest t on ties",
    "min_ber": "t minimising BER(t), smallest t on ties; the same point as Youden's maximum of 1 - FPR - FNR",
    "reference_points_role": "they describe the curves; they are not claims that a rate is achieved on new images",
    "bootstrap": "resamples of all originals with replacement; a drawn original brings all its copies; the same "
                 "resamples serve the four hashes; each resample recomputes the cell rates, FPR, FNR, BER and "
                 "the four reference points",
    "curve_intervals": "2.5th and 97.5th percentiles (linear interpolation) of the resampled values at each t",
    "bootstrap_summary": "mode (smallest on ties) and the 2.5th-97.5th percentile range over the resamples in "
                         "which the point is defined; whole bits: lower bound rounded down, upper bound up",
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
    "ceiling_theoretical": "32 bits: each bit of a uniformly random reference differs with probability 1/2",
    "ceiling_unrelated_pairs": "all reference pairs of step 3, described only (each original is in two pairs)",
    "ceiling_pinned": "distances from the pinned photograph of step 3b to every original, described only",
    "ceiling_by_original": "one row per original: its four hashes as recorded by step 3, the pinned photograph's "
                           "four hashes as recorded by step 3b, and the distance in bits for each hash as recorded "
                           "by step 3b; every distance is recomputed from the two hashes and must agree",
    "ceiling_pinned_spread": "for each original taken in turn as the single reference, the mean distance to all "
                             "other originals; range and percentiles of these means, and where the pinned "
                             "photograph's mean falls among them",
}

# Figure colours: fixed per group, checked for colour-vision deficiencies; the pinned photograph is drawn in
# grey with a dashed line so it never relies on colour alone
COLOURS = {"benign": "#2a78d6", "altering": "#eb6834", "unrelated": "#1baf7a", "pinned": "#52514e"}
LABELS = {"benign": "Benign copies", "altering": "Edited copies", "unrelated": "Unrelated pairs",
          "pinned": "Pinned photograph"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dddcd6"


class IntegrityError(RuntimeError):
    """An input file or record does not match what the step that wrote it recorded."""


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
    for name in RECORDED:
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


def _id_key(s):
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


# ---------------------------------------------------------------- reading and checking the two inputs
def load_step3(in_dir, allow_unpinned=False):
    """Check step 3's records and the SHA-256 of the files this script reads. Returns (meta, checksums)."""
    for name in ("run_metadata.json",) + STEP3_FILES:
        if not (in_dir / name).is_file():
            raise IntegrityError(f"{in_dir / name} is missing: --in must be the output folder of step 3.")
    meta = json.loads((in_dir / "run_metadata.json").read_text())
    recorded = meta.get("outputs_sha256") or {}
    sums = {}
    for name in STEP3_FILES:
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


def load_pinned(pinned_dir, step3_hashes_sha, allow_unpinned=False):
    """Check step 3b's record: its files, its checks, and that it used this step-3 run. Returns (meta, checksums)."""
    for name in ("run_metadata.json",) + PINNED_FILES:
        if not (pinned_dir / name).is_file():
            raise IntegrityError(f"{pinned_dir / name} is missing: --pinned must be the output folder of step 3b.")
    meta = json.loads((pinned_dir / "run_metadata.json").read_text())
    recorded = meta.get("outputs_sha256") or {}
    sums = {}
    for name in PINNED_FILES:
        sums[name] = sha256_file(pinned_dir / name)
        if recorded.get(name) != sums[name]:
            raise IntegrityError(f"{name}: SHA-256 differs from the one step 3b recorded in run_metadata.json.")
    checks = meta.get("checks") or {}
    if not checks or not all(v for k, v in checks.items() if k != "originals"):
        raise IntegrityError("step 3b's checks are not all recorded as passed.")
    if ((meta.get("inputs") or {}).get("step3") or {}).get("hashes_sha256") != step3_hashes_sha:
        raise IntegrityError("step 3b used another step-3 run: the SHA-256 of hashes.csv it recorded differs.")
    if (meta.get("unpinned_packages") or meta.get("versions_differing_from_step3")) and not allow_unpinned:
        raise IntegrityError("step 3b ran with package versions other than the protocol pins or step 3's.")
    return meta, sums


def read_cell_counts(path):
    """Cells in catalogue order with their stratum, usable originals per half and originals per half."""
    cells, stratum, n_ok, n_orig = [], {}, {}, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            half, cell = r["half"], r["cell"]
            if half not in HALVES:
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
        for half in HALVES:
            if (half, cell) not in n_ok:
                raise IntegrityError(f"cell_counts.csv: no row for {half}/{cell}.")
    total = {c: n_ok[("calibration", c)] + n_ok[("test", c)] for c in cells}
    return cells, stratum, total, n_ok, n_orig


def read_distances(path, cells, total_ok):
    """Distances of every original as {hash: array[original, cell]}, -1 where there is no usable copy.

    Returns (ids, dist, half per original, rows read)."""
    col = {c: j for j, c in enumerate(cells)}
    per = {h: {} for h in HASHES}
    half_of = {}
    n_rows = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n_rows += 1
            h, cell, iid, half = r["hash"], r["cell"], r["image_id"], r["half"]
            if half not in HALVES:
                raise IntegrityError(f"distances.csv: unknown half {half!r}.")
            if half_of.setdefault(iid, half) != half:
                raise IntegrityError(f"distances.csv: image {iid} is listed in both halves.")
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
        raise IntegrityError("distances.csv has no rows.")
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
        if int(present[:, j].sum()) != total_ok[cell]:
            raise IntegrityError(f"cell {cell}: distances.csv has {int(present[:, j].sum())} copies, "
                                 f"cell_counts.csv says {total_ok[cell]}.")
    return ids, dist, half_of, n_rows


def read_pairs(path):
    """Distances between unrelated originals (all reference pairs, both halves), as {hash: array}."""
    per = {h: {} for h in HASHES}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["hash"] not in per or r["pair_id"] in per[r["hash"]]:
                raise IntegrityError(f"reference_pairs.csv: unknown hash or repeated pair {r['pair_id']}.")
            per[r["hash"]][r["pair_id"]] = int(r["distance_bits"])
    keys = sorted(per[HASHES[0]])
    if not keys:
        raise IntegrityError("reference_pairs.csv has no rows.")
    for h in HASHES:
        if sorted(per[h]) != keys:
            raise IntegrityError("reference_pairs.csv: the four hashes do not cover the same pairs.")
    return {h: np.array([per[h][k] for k in keys], dtype=np.int16) for h in HASHES}


def read_original_hashes(path, ids):
    """The originals' hashes as {hash: uint64 array}, in the order of ids."""
    per = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["item"] != "original":
                continue
            if r["image_id"] in per:
                raise IntegrityError(f"hashes.csv lists original {r['image_id']} twice.")
            per[r["image_id"]] = r
    if set(per) != set(ids):
        raise IntegrityError("hashes.csv and distances.csv do not list the same originals.")
    return {h: np.array([int(per[i][h], 16) for i in ids], dtype=np.uint64) for h in HASHES}


def read_pinned_distances(path, ids, half_of):
    """Distances from the pinned photograph to every original, as {hash: array} in the order of ids."""
    per = {h: {} for h in HASHES}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            h, iid = r["hash"], r["image_id"]
            if h not in per or iid in per[h]:
                raise IntegrityError(f"pinned_distances.csv: unknown hash or repeated row (image {iid}, {h}).")
            if half_of.get(iid) not in (None, r["half"]):
                raise IntegrityError(f"pinned_distances.csv: image {iid} is in another half than in step 3.")
            d = int(r["distance_bits"])
            if not 0 <= d <= N_BITS:
                raise IntegrityError(f"pinned_distances.csv: distance {d} outside 0-{N_BITS}.")
            per[h][iid] = d
    for h in HASHES:
        if set(per[h]) != set(ids):
            raise IntegrityError("pinned_distances.csv and distances.csv do not list the same originals.")
    return {h: np.array([per[h][i] for i in ids], dtype=np.int16) for h in HASHES}


def read_original_hex(path, ids):
    """The originals' hashes as written by step 3 (16 hex digits each): {image_id: {hash: hex}}."""
    per = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["item"] == "original":
                per[r["image_id"]] = {h: r[h] for h in HASHES}
    if set(per) != set(ids):
        raise IntegrityError("hashes.csv and distances.csv do not list the same originals.")
    for iid, hx in per.items():
        for h, v in hx.items():
            if len(v) != N_BITS // 4 or any(ch not in "0123456789abcdef" for ch in v):
                raise IntegrityError(f"hashes.csv: {h} of original {iid} is not {N_BITS // 4} lowercase hex digits.")
    return per


def read_pinned_reference(path):
    """The pinned photograph's record from step 3b: (image_id, {hash: hex})."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise IntegrityError(f"pinned_reference.csv must hold exactly one row; it holds {len(rows)}.")
    r = rows[0]
    hx = {h: r.get(h) or "" for h in HASHES}
    for h, v in hx.items():
        if len(v) != N_BITS // 4 or any(ch not in "0123456789abcdef" for ch in v):
            raise IntegrityError(f"pinned_reference.csv: {h} is not {N_BITS // 4} lowercase hex digits.")
    return r.get("image_id", ""), hx


def hamming_hex(a, b):
    """Hamming distance in bits between two hashes written as hex digits."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def ceiling_by_original(ids, orig_hex, ref_hex, pinned):
    """One row per original (in the order of ids): its hashes, the pinned photograph's hashes, the distances.

    The distances are those recorded by step 3b (pinned: {hash: array in the order of ids}); each is recomputed
    from the two hashes, and any disagreement stops the run."""
    order = ("phash", "ahash", "whash", "dhash")
    rows = []
    for i, iid in enumerate(ids):
        row = {"image_id": iid}
        row.update({f"original_{h}": orig_hex[iid][h] for h in order})
        row.update({f"reference_{h}": ref_hex[h] for h in order})
        for h in order:
            d = int(pinned[h][i])
            if hamming_hex(orig_hex[iid][h], ref_hex[h]) != d:
                raise IntegrityError(f"pinned_distances.csv: the {h} distance of original {iid} ({d} bits) differs "
                                     f"from the one computed from hashes.csv and pinned_reference.csv.")
            row[f"distance_{h}_bits"] = d
        rows.append(row)
    return rows


CEILING_TABLE_FIELDS = (["image_id"] + [f"original_{h}" for h in ("phash", "ahash", "whash", "dhash")]
                        + [f"reference_{h}" for h in ("phash", "ahash", "whash", "dhash")]
                        + [f"distance_{h}_bits" for h in ("phash", "ahash", "whash", "dhash")])


# ---------------------------------------------------------------- Excel workbook (standard library only)
def _xml(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def _col(j):
    """Column letters for a 0-based index."""
    s = ""
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        s = chr(65 + r) + s
    return s


def write_ceiling_xlsx(path, rows, reference_id):
    """The ceiling-by-original table as a one-sheet .xlsx, written with zipfile only (no extra package).

    Hashes are written as text, so leading zeros and hex digits are kept; ids and distances as numbers. The file
    is byte-identical for the same rows (fixed timestamps in the archive)."""
    import zipfile
    names = {"phash": "pHash", "ahash": "aHash", "whash": "wHash", "dhash": "dHash"}
    order = ("phash", "ahash", "whash", "dhash")
    groups = [("Original image", 0, 4), (f"Reference image (pinned photograph, COCO {reference_id})", 5, 8),
              ("Hamming distance, original vs reference (bits)", 9, 12)]
    header = (["Original image ID (COCO)"] + [f"Original {names[h]}" for h in order]
              + [f"Reference {names[h]}" for h in order] + [f"Hamming distance {names[h]} (bits)" for h in order])
    fill_of = [2] * 5 + [3] * 4 + [4] * 4          # style ids below: 2-4 header fills, 5 text body, 6 number body
    widths = [14] + [20] * 8 + [16] * 4

    def cell(ref, value, style, text):
        if text:
            return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t>{_xml(value)}</t></is></c>'
        return f'<c r="{ref}" s="{style}"><v>{value}</v></c>'

    out_rows = []
    r1 = "".join(cell(f"{_col(j)}1", groups[[g for g in range(3) if groups[g][1] <= j <= groups[g][2]][0]][0]
                      if j in (0, 5, 9) else "", fill_of[j] + 5, True) for j in range(13))
    out_rows.append(f'<row r="1">{r1}</row>')
    r2 = "".join(cell(f"{_col(j)}2", t, fill_of[j] + 5, True) for j, t in enumerate(header))
    out_rows.append(f'<row r="2" ht="30" customHeight="1">{r2}</row>')
    for k, row in enumerate(rows, 3):
        vals = [row[f] for f in CEILING_TABLE_FIELDS]
        cs = []
        for j, v in enumerate(vals):
            if j == 0:
                cs.append(cell(f"A{k}", int(v), 1, False) if str(v).isdigit() else cell(f"A{k}", v, 1, True))
            elif j <= 8:
                cs.append(cell(f"{_col(j)}{k}", v, 5, True))
            else:
                cs.append(cell(f"{_col(j)}{k}", int(v), 1, False))
        out_rows.append(f'<row r="{k}">{"".join(cs)}</row>')
    last = len(rows) + 2
    cols = "".join(f'<col min="{j + 1}" max="{j + 1}" width="{w}" customWidth="1"/>' for j, w in enumerate(widths))
    merges = "".join(f'<mergeCell ref="{_col(a)}1:{_col(b)}1"/>' for _, a, b in groups)
    sheet = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
             f'<dimension ref="A1:M{last}"/>'
             '<sheetViews><sheetView workbookViewId="0"><pane xSplit="1" ySplit="2" topLeftCell="B3" '
             'activePane="bottomRight" state="frozen"/></sheetView></sheetViews>'
             f'<cols>{cols}</cols><sheetData>{"".join(out_rows)}</sheetData>'
             f'<autoFilter ref="A2:M{last}"/><mergeCells count="3">{merges}</mergeCells></worksheet>')
    styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
              '<numFmts count="0"/>'
              '<fonts count="3"><font><sz val="10"/><name val="Arial"/></font>'
              '<font><b/><sz val="10"/><name val="Arial"/></font>'
              '<font><sz val="10"/><name val="Consolas"/></font></fonts>'
              '<fills count="5"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
              '<fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/></patternFill></fill>'
              '<fill><patternFill patternType="solid"><fgColor rgb="FFE2EFDA"/></patternFill></fill>'
              '<fill><patternFill patternType="solid"><fgColor rgb="FFFCE4D6"/></patternFill></fill></fills>'
              '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
              '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
              '<cellXfs count="10">'
              '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
              '<xf numFmtId="1" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1" applyAlignment="1">'
              '<alignment horizontal="center"/></xf>'
              '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
              '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
              '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
              '<xf numFmtId="49" fontId="2" fillId="0" borderId="0" xfId="0" applyNumberFormat="1" applyFont="1" '
              'applyAlignment="1"><alignment horizontal="center"/></xf>'
              '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
              + "".join(f'<xf numFmtId="49" fontId="1" fillId="{f}" borderId="0" xfId="0" applyFont="1" applyFill="1" '
                        'applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
                        for f in (2, 3, 4))
              + '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
              '</styleSheet>')
    workbook = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="Hashes and distances" sheetId="1" r:id="rId1"/></sheets>'
                '<definedNames><definedName name="_xlnm._FilterDatabase" localSheetId="0" hidden="1">'
                f"'Hashes and distances'!$A$2:$M${last}</definedName></definedNames></workbook>")
    rels_wb = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
               'worksheet" Target="worksheets/sheet1.xml"/>'
               '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
               'styles" Target="styles.xml"/></Relationships>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument" Target="xl/workbook.xml"/></Relationships>')
    types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/>'
             '<Override PartName="/xl/workbook.xml" '
             'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
             '<Override PartName="/xl/worksheets/sheet1.xml" '
             'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
             '<Override PartName="/xl/styles.xml" '
             'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>')
    tmp = path.with_suffix(path.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in (("[Content_Types].xml", types), ("_rels/.rels", rels), ("xl/workbook.xml", workbook),
                           ("xl/_rels/workbook.xml.rels", rels_wb), ("xl/styles.xml", styles),
                           ("xl/worksheets/sheet1.xml", sheet)):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data.encode("utf-8"))
    os.replace(tmp, path)


# ---------------------------------------------------------------- statistics (pure functions)
def cell_histograms(d):
    """Copies at each distance 0..64 per cell: array[cell, 65]. d is array[original, cell], -1 = no copy."""
    out = np.zeros((d.shape[1], N_BITS + 1), dtype=np.int64)
    for j in range(d.shape[1]):
        v = d[:, j]
        out[j] = np.bincount(v[v >= 0], minlength=N_BITS + 1)
    return out


def curves(hist, benign, altering):
    """FPR(t) and FNR(t), t = 0..64, with equal weight per cell. hist is [cell, 65]; benign/altering index lists."""
    n = hist.sum(axis=1).astype(float)
    cum = np.cumsum(hist, axis=1) / n[:, None]            # share of the cell's copies with distance <= t
    return (1.0 - cum[benign]).mean(axis=0), cum[altering].mean(axis=0)


def pooled_curves(hist, benign, altering):
    """The same two shares over all copies of the included cells taken together (no equal weight)."""
    hb, ha = hist[benign].sum(axis=0), hist[altering].sum(axis=0)
    return 1.0 - np.cumsum(hb) / hb.sum(), np.cumsum(ha) / ha.sum()


def thresholds(fpr, fnr, alpha=ALPHA, beta=BETA):
    """(tau_high, tau_low): smallest t with FPR(t) <= alpha; largest t with FNR(t) <= beta, or None."""
    tau_high = int(np.argmax(fpr <= alpha + EPS))         # FPR(64) = 0, so one always exists
    ok = np.nonzero(fnr <= beta + EPS)[0]
    return tau_high, (int(ok[-1]) if ok.size else None)


def reference_points(fpr, fnr):
    """Single-threshold references: equal-error point and minimum-BER point (smallest t on ties)."""
    gap = np.abs(fpr - fnr)
    eer = int(np.argmax(gap <= gap.min() + EPS))
    ber = (fpr + fnr) / 2.0
    min_ber = int(np.argmax(ber <= ber.min() + EPS))
    return eer, min_ber


def auc_from_hist(edited, benign):
    """P(edited distance > benign distance) + 0.5 P(equal), from two histograms over 0..64."""
    e, b = np.asarray(edited, float), np.asarray(benign, float)
    below = np.concatenate([[0.0], np.cumsum(b)[:-1]])    # benign copies strictly below t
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
    fpr = 1.0 - np.cumsum(np.exp(betabinomial_logpmf(*fit_benign)))
    fnr = np.cumsum(np.exp(betabinomial_logpmf(*fit_altering)))
    fpr[-1] = 0.0
    return thresholds(fpr, fnr, alpha, beta)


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


def single_reference_means(hashes):
    """For each original taken as the only reference: mean Hamming distance to all the other originals.

    hashes: uint64 array of the originals' hashes (one hash function). Returns a float array, one per original."""
    n = hashes.size
    out = np.empty(n)
    for i in range(n):
        d = np.bitwise_count(hashes ^ hashes[i]).astype(np.int64)
        out[i] = (d.sum() - d[i]) / (n - 1)
    return out


def resample_counts(seed, n_resamples, n):
    """How many times each of the n originals is drawn in each resample: array[resample, original]."""
    idx = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    out = np.zeros((n_resamples, n), dtype=np.float32)
    for r in range(n_resamples):
        out[r] = np.bincount(idx[r], minlength=n)
    return out


def bootstrap(dist, weights, benign, altering, alpha=ALPHA, beta=BETA, batch=250):
    """Curves, reference points and AUCs recomputed on every resample, for one hash.

    dist: array[original, cell] (-1 = no copy); weights: array[resample, original] from resample_counts();
    benign/altering: indices of the included cells. Returns a dict of arrays over the resamples: FPR, FNR
    [resample, t]; cum [resample, cell, t] = each cell's share of copies at distance <= t (NaN if the cell is
    empty in that resample); the four points (tau_low -1 where undefined); pooled and per-cell AUC."""
    n_orig, n_cells = dist.shape
    onehot = np.zeros((n_orig, n_cells * (N_BITS + 1)), dtype=np.float32)
    rows, cols = np.nonzero(dist >= 0)
    onehot[rows, cols * (N_BITS + 1) + dist[rows, cols]] = 1.0
    n_res = weights.shape[0]
    out = dict(FPR=np.zeros((n_res, N_BITS + 1)), FNR=np.zeros((n_res, N_BITS + 1)),
               cum=np.zeros((n_res, n_cells, N_BITS + 1), dtype=np.float32),
               tau_high=np.zeros(n_res, int), tau_low=np.zeros(n_res, int), equal_error=np.zeros(n_res, int),
               min_ber=np.zeros(n_res, int), auc_pooled=np.zeros(n_res), auc_cell=np.zeros((n_res, len(altering))),
               empty_cell=np.zeros(n_res, bool))
    for s in range(0, n_res, batch):
        sl = slice(s, s + batch)
        w = weights[sl]
        hist = (w @ onehot).astype(np.float64).reshape(w.shape[0], n_cells, N_BITS + 1)
        n = hist.sum(axis=2)
        valid = n > 0
        cum = np.cumsum(hist, axis=2) / np.where(valid, n, 1.0)[:, :, None]
        out["cum"][sl] = np.where(valid[:, :, None], cum, np.nan)
        vb, va = valid[:, benign], valid[:, altering]
        out["empty_cell"][sl] = ~(vb.all(axis=1) & va.all(axis=1))
        f = ((1.0 - cum[:, benign]) * vb[:, :, None]).sum(axis=1) / np.maximum(vb.sum(axis=1), 1)[:, None]
        g = (cum[:, altering] * va[:, :, None]).sum(axis=1) / np.maximum(va.sum(axis=1), 1)[:, None]
        out["FPR"][sl], out["FNR"][sl] = f, g
        out["tau_high"][sl] = np.argmax(f <= alpha + EPS, axis=1)
        ok = g <= beta + EPS
        last = N_BITS - np.argmax(ok[:, ::-1], axis=1)
        out["tau_low"][sl] = np.where(ok.any(axis=1), last, -1)
        gap = np.abs(f - g)
        out["equal_error"][sl] = np.argmax(gap <= gap.min(axis=1, keepdims=True) + EPS, axis=1)
        ber = (f + g) / 2.0
        out["min_ber"][sl] = np.argmax(ber <= ber.min(axis=1, keepdims=True) + EPS, axis=1)
        b = hist[:, benign].sum(axis=1)
        below = np.concatenate([np.zeros((b.shape[0], 1)), np.cumsum(b, axis=1)[:, :-1]], axis=1) + 0.5 * b
        e = hist[:, altering]
        nb = b.sum(axis=1)
        num = np.einsum("rck,rk->rc", e, below)
        ne = e.sum(axis=2)
        out["auc_cell"][sl] = num / np.where(ne > 0, ne, 1.0) / nb[:, None]
        out["auc_pooled"][sl] = num.sum(axis=1) / (ne.sum(axis=1) * nb)
    return out


def summarise_point(values):
    """Mode (smallest on ties) and a whole-bit 2.5th-97.5th percentile range of the defined values."""
    v = np.asarray(values)
    v = v[v >= 0]
    if v.size == 0:
        return dict(mode=None, low=None, high=None, n_defined=0)
    counts = np.bincount(v, minlength=N_BITS + 1)
    return dict(mode=int(np.argmax(counts)), low=int(np.percentile(v, 2.5, method="lower")),
                high=int(np.percentile(v, 97.5, method="higher")), n_defined=int(v.size))


def interval(values, axis=0):
    """2.5th and 97.5th percentiles (linear interpolation), ignoring NaN (an empty cell in a resample)."""
    return np.nanpercentile(values, 2.5, axis=axis), np.nanpercentile(values, 97.5, axis=axis)


# ---------------------------------------------------------------- figures
def make_figures(out_dir, per_hash):
    """Three PNG figures per hash. One y-axis each; fixed colours per group; reference points as lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "legend.frameon": False})
    t = np.arange(N_BITS + 1)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    written = []

    def ceiling(ax):
        ax.axvline(THEORETICAL_CEILING, color=INK2, linewidth=1, linestyle=(0, (1, 3)),
                   label="32 bits: random reference")

    def mark_points(ax, r):
        ax.axvline(r["tau_high"] + 0.5, color=INK2, linewidth=1.2, linestyle="--",
                   label=f"$\\tau_{{high}}$ = {r['tau_high']}: smallest t with FPR ≤ {ALPHA:.0%}")
        if r["tau_low"] is not None:
            ax.axvline(r["tau_low"] + 0.5, color=INK2, linewidth=1.2, linestyle=":",
                       label=f"$\\tau_{{low}}$ = {r['tau_low']}: largest t with FNR ≤ {BETA:.0%}")
        else:
            ax.plot([], [], " ", label="$\\tau_{low}$ undefined")

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=150, metadata={"Software": None})
        plt.close(fig)
        written.append(f"figures/{name}")

    for h, r in per_hash.items():
        shares = {g: r["pooled"][g] / max(r["pooled"][g].sum(), 1) for g in ("benign", "altering", "unrelated", "pinned")}
        style = {g: "--" if g == "pinned" else "-" for g in shares}
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for g, s in shares.items():
            ax.step(t, s, where="mid", color=COLOURS[g], linewidth=2, linestyle=style[g], label=LABELS[g])
        ax.set_ylim(0, max(float(s.max()) for s in shares.values()) * 1.05)
        ceiling(ax)
        ax.set_xlim(-0.5, N_BITS + 0.5)
        ax.set_xlabel("Distance to the original (bits changed, 0–64)")
        ax.set_ylabel("Share of copies or pairs")
        ax.set_title(f"{h}: where the distances fall (all originals)", loc="left", fontsize=11)
        ax.legend(loc="upper right")
        save(fig, f"step11_{h}_distributions.png")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for g, s in shares.items():
            ax.step(t, np.cumsum(s), where="post", color=COLOURS[g], linewidth=2, linestyle=style[g], label=LABELS[g])
        ax.set_ylim(0, 1.02)
        ceiling(ax)
        ax.set_xlim(-0.5, N_BITS + 0.5)
        ax.set_xlabel("Distance t (bits)")
        ax.set_ylabel("Share at distance t or less")
        ax.set_title(f"{h}: cumulative distributions (all originals)", loc="left", fontsize=11)
        ax.legend(loc="lower right")
        save(fig, f"step11_{h}_cumulative.png")

        fig, ax = plt.subplots(figsize=(11, 4.5))
        for key, colour, ls, label in (("FPR", COLOURS["benign"], "-", "FPR(t): benign copies flagged"),
                                       ("FNR", COLOURS["altering"], "-", "FNR(t): altered copies accepted"),
                                       ("BER", INK2, "--", "BER(t): balanced error rate (neutral summary)")):
            lo, hi = r["ci"][key]
            ax.fill_between(t, lo, hi, step="post", color=colour, alpha=0.18, linewidth=0)
            ax.step(t, r[key], where="post", color=colour, linewidth=2, linestyle=ls, label=label)
        ax.axhline(ALPHA, color=INK2, linewidth=1, linestyle="-.", label=f"reference rate {ALPHA:.0%}")
        ax.set_ylim(0, 1.02)
        mark_points(ax, r)
        ceiling(ax)
        ax.set_xlim(-0.5, N_BITS + 0.5)
        ax.set_xlabel("Decision distance t (bits): flag as altered if d > t")
        ax.set_ylabel("Rate, equal weight per cell (95% band)")
        ax.set_title(f"{h}: error rates against the decision distance (all originals)", loc="left", fontsize=11)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5)
        save(fig, f"step13_{h}_error_curves.png")
    return written


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Step 4: Analysis P1, error curves, on all originals (protocol v4, steps 11-15).")
    ap.add_argument("--in", dest="in_dir", required=True, help="step-3 output folder (distances.csv, ...)")
    ap.add_argument("--pinned", dest="pinned_dir", required=True, help="step-3b output folder (pinned_distances.csv, ...)")
    ap.add_argument("--out", dest="out_dir", required=True, help="new output folder for the Analysis-P1 results")
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES,
                    help=f"bootstrap resamples (protocol value: {N_RESAMPLES}; other values are for rehearsals "
                         "and tests, and are recorded)")
    ap.add_argument("--min-per-cell", type=int, default=MIN_PER_CELL,
                    help=f"usable originals a cell needs in the whole set (protocol value: {MIN_PER_CELL}; other "
                         "values are for tests, and are recorded)")
    ap.add_argument("--no-figures", action="store_true", help="skip the PNG figures (recorded)")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="run even if package versions differ from the protocol pins (recorded in run_metadata.json)")
    a = ap.parse_args(argv)
    t0 = time.time()
    in_dir, pin_dir, out = (Path(p).expanduser().resolve() for p in (a.in_dir, a.pinned_dir, a.out_dir))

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
    for src in (in_dir, pin_dir):
        if out == src or src in out.parents:
            raise SystemExit("Error: OUT must not be inside an input folder.")
    if a.resamples < 1 or a.min_per_cell < 1:
        raise SystemExit("Error: --resamples and --min-per-cell must be positive.")

    try:
        step3, sums = load_step3(in_dir, a.allow_unpinned)
        step3b, pin_sums = load_pinned(pin_dir, sums["hashes.csv"], a.allow_unpinned)
        cells, stratum, total_ok, n_ok, n_orig = read_cell_counts(in_dir / "cell_counts.csv")
        ids, dist, half_of, n_rows = read_distances(in_dir / "distances.csv", cells, total_ok)
        pairs = read_pairs(in_dir / "reference_pairs.csv")
        orig_hashes = read_original_hashes(in_dir / "hashes.csv", ids)
        pinned = read_pinned_distances(pin_dir / "pinned_distances.csv", ids, half_of)
        pinned_id, pinned_hex = read_pinned_reference(pin_dir / "pinned_reference.csv")
        ceiling_table = ceiling_by_original(ids, read_original_hex(in_dir / "hashes.csv", ids), pinned_hex, pinned)
    except IntegrityError as e:
        raise SystemExit(f"Error: {e} Nothing was written.")
    if len(ids) != sum(n_orig.values()):
        raise SystemExit(f"Error: distances.csv has {len(ids)} originals, cell_counts.csv says "
                         f"{sum(n_orig.values())}. Nothing was written.")
    seed = step3["settings"]["seed"]
    boot_seed = derive_seed(seed, BOOTSTRAP_LABEL)

    # Which cells enter the averages (minimum-observations rule, on the whole set)
    included = [c for c in cells if total_ok[c] >= a.min_per_cell]
    descriptive = [c for c in cells if c not in included]
    col = {c: j for j, c in enumerate(cells)}
    benign = [col[c] for c in included if stratum[c] == "benign"]
    altering = [col[c] for c in included if stratum[c] == "altering"]
    if not benign or not altering:
        raise SystemExit("Error: no benign or no editing cell meets the minimum-observations rule. "
                         "Nothing was written.")
    print(f"Step 4 (Analysis P1, error curves): {len(ids)} originals, {len(cells)} cells ({len(benign)} benign and {len(altering)} "
          f"editing cells in the averages, {len(descriptive)} descriptive only), {a.resamples} resamples -> {out}")

    weights = resample_counts(boot_seed, a.resamples, len(ids))
    level = FAMILY_LEVEL / len(HASHES)
    results, per_hash = {}, {}
    summary_rows, count_rows, ceiling_rows, wil_rows, auc_rows = [], [], [], [], []
    curve_rows, cell_curve_rows, point_rows, boot_rows, bdist_rows, bb_rows, cell_rows = [], [], [], [], [], [], []

    for h in HASHES:
        d = dist[h]
        hist = cell_histograms(d)
        n = hist.sum(axis=1)
        bs = bootstrap(d, weights, benign, altering)

        # ---- step 11: typical distances and the axis ceiling
        pooled = {"benign": hist[[j for j, c in enumerate(cells) if stratum[c] == "benign"]].sum(axis=0),
                  "altering": hist[[j for j, c in enumerate(cells) if stratum[c] == "altering"]].sum(axis=0),
                  "unrelated": np.bincount(pairs[h], minlength=N_BITS + 1),
                  "pinned": np.bincount(pinned[h], minlength=N_BITS + 1)}
        notes = {"benign": "all cells", "altering": "all cells", "unrelated": "reference pairs",
                 "pinned": "pinned photograph to every original"}
        groups = [(g, g if g in STRATA else "reference", notes[g], pooled[g]) for g in pooled]
        groups += [(c, stratum[c], "in averages" if c in included else "descriptive only", hist[col[c]])
                   for c in cells]
        for name, kind, note, hg in groups:
            summary_rows.append(dict(hash=h, group=name, stratum=kind, note=note,
                                     **{k: fnum(v) for k, v in describe(hg).items()}))
            cum = np.cumsum(hg) / max(hg.sum(), 1)
            count_rows += [dict(hash=h, group=name, distance_bits=k, copies=int(hg[k]), cumulative_share=fnum(cum[k]))
                           for k in range(N_BITS + 1)]
        spread = single_reference_means(orig_hashes[h])
        pin_mean = float(pinned[h].mean())
        un, pn = describe(pooled["unrelated"]), describe(pooled["pinned"])
        ceiling_rows += [
            dict(hash=h, line="theoretical", value_bits=THEORETICAL_CEILING, n="", median="", mean="", p5="", p95="",
                 note="expected distance to a uniformly random 64-bit reference"),
            dict(hash=h, line="unrelated_pairs", value_bits=fnum(un["mean"]), n=un["n"], median=fnum(un["median"]),
                 mean=fnum(un["mean"]), p5=fnum(un["p5"]), p95=fnum(un["p95"]),
                 note="mean distance between two different originals"),
            dict(hash=h, line="pinned_photograph", value_bits=fnum(pin_mean), n=pn["n"], median=fnum(pn["median"]),
                 mean=fnum(pn["mean"]), p5=fnum(pn["p5"]), p95=fnum(pn["p95"]),
                 note="mean distance from the pinned photograph to every original"),
            dict(hash=h, line="single_reference_spread", value_bits="", n=spread.size,
                 median=fnum(float(np.median(spread))), mean=fnum(float(spread.mean())),
                 p5=fnum(float(np.percentile(spread, 2.5))), p95=fnum(float(np.percentile(spread, 97.5))),
                 note=f"mean distance to the others, each original taken as the only reference: min "
                      f"{spread.min():.3f}, max {spread.max():.3f}; p5/p95 columns hold the 2.5th/97.5th "
                      f"percentiles; the pinned photograph's mean is above {float((spread < pin_mean).mean()):.1%} "
                      f"of them")]

        # ---- step 13: error curves and the reference points
        fpr, fnr = curves(hist, benign, altering)
        ber = (fpr + fnr) / 2.0
        p_fpr, p_fnr = pooled_curves(hist, benign, altering)
        tau_high, tau_low = thresholds(fpr, fnr)
        eer, min_ber = reference_points(fpr, fnr)
        ci = {"FPR": interval(bs["FPR"]), "FNR": interval(bs["FNR"]),
              "BER": interval((bs["FPR"] + bs["FNR"]) / 2.0)}
        curve_rows += [dict(hash=h, t=t, FPR=fnum(fpr[t], 9), FPR_ci_low=fnum(ci["FPR"][0][t], 9),
                            FPR_ci_high=fnum(ci["FPR"][1][t], 9), FNR=fnum(fnr[t], 9),
                            FNR_ci_low=fnum(ci["FNR"][0][t], 9), FNR_ci_high=fnum(ci["FNR"][1][t], 9),
                            BER=fnum(ber[t], 9), BER_ci_low=fnum(ci["BER"][0][t], 9),
                            BER_ci_high=fnum(ci["BER"][1][t], 9), FPR_pooled_copies=fnum(p_fpr[t], 9),
                            FNR_pooled_copies=fnum(p_fnr[t], 9)) for t in range(N_BITS + 1)]
        cum_point = np.cumsum(hist, axis=1) / np.maximum(n, 1)[:, None]
        cell_lo, cell_hi = interval(bs["cum"])
        for c in cells:
            j = col[c]
            is_b = stratum[c] == "benign"
            rate = 1.0 - cum_point[j] if is_b else cum_point[j]
            lo, hi = (1.0 - cell_hi[j], 1.0 - cell_lo[j]) if is_b else (cell_lo[j], cell_hi[j])
            errors = int(n[j]) - np.cumsum(hist[j]) if is_b else np.cumsum(hist[j])
            cell_curve_rows += [dict(hash=h, cell=c, stratum=stratum[c], measure="FPR" if is_b else "FNR",
                                     in_averages=fnum(c in included), usable_originals=int(n[j]), t=t,
                                     errors=int(errors[t]), rate=fnum(rate[t] if n[j] else None, 9),
                                     ci_low=fnum(lo[t], 9), ci_high=fnum(hi[t], 9)) for t in range(N_BITS + 1)]
        points = {"tau_high": tau_high, "tau_low": tau_low, "equal_error": eer, "min_ber": min_ber}
        for p in POINTS:
            t = points[p]
            point_rows.append(dict(hash=h, point=p, t="undefined" if t is None else t,
                                   FPR=fnum(None if t is None else fpr[t], 9), FNR=fnum(None if t is None else fnr[t], 9),
                                   BER=fnum(None if t is None else ber[t], 9), FNR_at_0=fnum(fnr[0], 9),
                                   definition=DEFINITIONS[p]))

        # ---- step 14: bootstrap of the reference points
        for p in POINTS:
            s = summarise_point(bs[p])
            boot_rows.append(dict(hash=h, point=p, point_estimate="undefined" if points[p] is None else points[p],
                                  mode=fnum(s["mode"]), range_low=fnum(s["low"]), range_high=fnum(s["high"]),
                                  resamples=a.resamples, resamples_defined=s["n_defined"],
                                  share_undefined=fnum(1 - s["n_defined"] / a.resamples)))
            vals, cnt = np.unique(bs[p], return_counts=True)
            bdist_rows += [dict(hash=h, point=p, value="undefined" if v < 0 else int(v), resamples=int(c))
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

        # ---- steps 14-15: every cell at tau_high and tau_low, with exact intervals
        rows_h = []
        for c in cells:
            hc, nc = hist[col[c]], int(n[col[c]])
            above = int(hc[tau_high + 1:].sum())
            lo, hi = clopper_pearson(above, nc)
            row = dict(hash=h, cell=c, stratum=stratum[c], in_averages=fnum(c in included), usable_originals=nc,
                       tau_high=tau_high, above_tau_high=above, share_above_tau_high=fnum(above / nc if nc else None),
                       share_above_ci_low=fnum(lo), share_above_ci_high=fnum(hi),
                       at_distance_0=int(hc[0]), share_at_distance_0=fnum(hc[0] / nc if nc else None),
                       tau_low="undefined" if tau_low is None else tau_low, at_or_below_tau_low="",
                       share_at_or_below_tau_low="", share_below_ci_low="", share_below_ci_high="",
                       false_positive_points="", worst="")
            if stratum[c] == "benign" and c in included:
                row["false_positive_points"] = fnum(100.0 * above / nc / len(benign), 4)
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
        worst_b["worst"] = "most false positives"
        worst_a["worst"] = "most copies at distance 0" if tau_low is None else "most false negatives"
        cell_rows += rows_h

        results[h] = dict(tau_high=tau_high, tau_low=tau_low, equal_error=eer, min_ber=min_ber,
                          FPR_at_tau_high=float(fpr[tau_high]),
                          FNR_at_tau_low=None if tau_low is None else float(fnr[tau_low]), FNR_at_0=float(fnr[0]),
                          BER_min=float(ber[min_ber]), worst_benign_cell=worst_b["cell"],
                          worst_editing_cell=worst_a["cell"], pinned_mean_distance=pin_mean,
                          unrelated_mean_distance=float(un["mean"]))
        per_hash[h] = dict(pooled=pooled, FPR=fpr, FNR=fnr, BER=ber, ci=ci, tau_high=tau_high, tau_low=tau_low)
        print(f"  {h}: tau_high = {tau_high} (FPR = {fpr[tau_high]:.4f}); tau_low = "
              + ("undefined" if tau_low is None else f"{tau_low} (FNR = {fnr[tau_low]:.4f})")
              + f"; FNR(0) = {fnr[0]:.4f}; minimum BER {ber[min_ber]:.4f} at t = {min_ber}; "
              + f"pooled AUC = {auc_rows[-len(scopes)]['auc']}")

    # ---- write
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "step11_summary.csv": (["hash", "group", "stratum", "note", "n", "median", "q1", "q3", "iqr", "p5", "p95",
                                "min", "max", "mean", "share_at_0"], summary_rows),
        "step11_distance_counts.csv": (["hash", "group", "distance_bits", "copies", "cumulative_share"], count_rows),
        "step11_ceiling.csv": (list(ceiling_rows[0]), ceiling_rows),
        "step12_wilcoxon.csv": (list(wil_rows[0]), wil_rows),
        "step12_auc.csv": (list(auc_rows[0]), auc_rows),
        "step13_error_curves.csv": (list(curve_rows[0]), curve_rows),
        "step13_cell_curves.csv": (list(cell_curve_rows[0]), cell_curve_rows),
        "step13_reference_points.csv": (list(point_rows[0]), point_rows),
        "step14_bootstrap.csv": (list(boot_rows[0]), boot_rows),
        "step14_bootstrap_distribution.csv": (["hash", "point", "value", "resamples"], bdist_rows),
        "step14_betabinomial.csv": (list(bb_rows[0]), bb_rows),
        "step15_cells.csv": (list(cell_rows[0]), cell_rows),
    }
    tables["step11a_ceiling_by_original.csv"] = (CEILING_TABLE_FIELDS, ceiling_table)
    for name, (fields, rows) in tables.items():
        write_csv(out / name, fields, rows)
    write_ceiling_xlsx(out / "step11a_ceiling_by_original.xlsx", ceiling_table, pinned_id)
    halves = {hf: sum(1 for i in ids if half_of[i] == hf) for hf in HALVES}
    cells_record = [dict(cell=c, stratum=stratum[c], usable_originals=total_ok[c],
                         by_step2_label={hf: n_ok[(hf, c)] for hf in HALVES}, in_averages=c in included)
                    for c in cells]
    refp = dict(protocol=dict(alpha=ALPHA, beta=BETA, n_bits=N_BITS, min_per_cell=a.min_per_cell,
                              positive="altered copy", rule="flag as altered if d > t",
                              role=DEFINITIONS["reference_points_role"]),
                source=dict(originals=len(ids), step3_distances_sha256=sums["distances.csv"],
                            analysis_p1_script_version=SCRIPT_VERSION),
                cells_in_averages=included, cells_descriptive_only=descriptive,
                reference_points={h: {p: results[h][p] for p in POINTS} for h in HASHES})
    (out / "reference_points.json.part").write_text(json.dumps(refp, indent=2))
    os.replace(out / "reference_points.json.part", out / "reference_points.json")
    figures = [] if a.no_figures else make_figures(out, per_hash)

    outputs = ["reference_points.json"] + list(tables) + ["step11a_ceiling_by_original.xlsx"] + figures
    meta = dict(
        settings=dict(script_version=SCRIPT_VERSION, in_dir=str(in_dir), pinned_dir=str(pin_dir), out_dir=str(out),
                      seed=seed, alpha=ALPHA, beta=BETA, min_per_cell=a.min_per_cell, resamples=a.resamples,
                      bootstrap_seed=boot_seed, bootstrap_seed_derivation=f"derive_seed(master seed, '{BOOTSTRAP_LABEL}')",
                      ci_level=CI_LEVEL, wilcoxon_level=level, figures=not a.no_figures,
                      allow_unpinned=a.allow_unpinned,
                      protocol_values=a.resamples == N_RESAMPLES and a.min_per_cell == MIN_PER_CELL),
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        script_sha256=sha256_file(Path(__file__)),
        environment=env, unpinned_packages=[dict(package=k, pinned=v, found=f) for k, v, f in diffs],
        inputs=dict(step3=dict(run_metadata_sha256=sha256_file(in_dir / "run_metadata.json"), verified_sha256=sums,
                               script_version=(step3.get("settings") or {}).get("script_version"),
                               script_sha256=step3.get("script_sha256")),
                    step3b=dict(run_metadata_sha256=sha256_file(pin_dir / "run_metadata.json"), verified_sha256=pin_sums,
                                script_version=(step3b.get("settings") or {}).get("script_version"),
                                script_sha256=step3b.get("script_sha256"), pinned=step3b.get("pinned")),
                    check="SHA-256 of each file recomputed against the record of the step that wrote it; step 3b "
                          "used the same step-3 hashes.csv",
                    originals=len(ids), originals_by_step2_label=halves, distance_rows_read=n_rows,
                    reference_pairs=int(pairs[HASHES[0]].size)),
        definitions=DEFINITIONS, cells=cells_record,
        bootstrap=dict(resamples_with_an_empty_cell=int(bs["empty_cell"].sum())),
        results=results,
        outputs_sha256={name: sha256_file(out / name) for name in outputs},
        seconds=round(time.time() - t0, 1))
    tmp = out / "run_metadata.json.part"
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, out / "run_metadata.json")
    print(f"Done: curves and reference points for {len(HASHES)} hashes, {len(tables)} tables, {len(figures)} "
          f"figures; {meta['seconds']} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
