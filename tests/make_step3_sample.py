# Copyright (c) 2026 Jose Luis del Valle <joseluisdelvalle@gmail.com>
# Released under the MIT License (see LICENSE).
"""Build a folder in the exact layout of step 3's output, filled with SYNTHETIC distances.

No image is hashed: distances are drawn from simple random models, so the tests and rehearsals of step 4
never touch real data. The layout, the field names and run_metadata.json follow P1S3_Hash_Distances 1.0.0.

    python3 tests/make_step3_sample.py OUT_DIR [originals_per_half] [seed]
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HASHES = ("ahash", "dhash", "phash", "whash")
DIST_FIELDS = ["image_id", "half", "cell", "stratum", "family", "op", "level", "target_share", "mask_share",
               "changed_share", "hash", "distance_bits"]
PAIR_FIELDS = ["pair_id", "half", "image_id_a", "image_id_b", "hash", "distance_bits"]
COUNT_FIELDS = ["half", "cell", "stratum", "n_originals", "n_ok", "n_not_applicable"]
BENIGN = ["jpeg_q90", "jpeg_q70", "jpeg_q50", "webp_q80", "webp_q50", "resize_x0.5", "resize_x0.75", "resize_x1.5",
          "brightness_p15", "brightness_m15", "contrast_p15", "contrast_m15", "gamma_0.8", "gamma_1.2",
          "noise_s2", "noise_s5", "blur_s0.5", "blur_s1", "sharpen_100", "rotate_1", "rotate_2", "rotate_5",
          "crop_2", "crop_5"]
AREAS = (1, 2, 5, 10, 20)
ALTERING = [f"{op}_a{a}" for op in ("splice", "removal", "copymove") for a in AREAS]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_sample(out, n_per_half=300, seed=1, poison_test=False, removal_share=0.55, zero_share=(0.35, 0.25, 0.12, 0.05, 0.02),
                test_availability=None, sanity_passed=True):
    """Write a synthetic step-3 folder. poison_test=True replaces every test-half distance by another value
    (same rows, same counts), to prove that step 4 never uses them. test_availability maps a cell to the share
    of TEST originals that have it (default: same as calibration)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    test_availability = test_availability or {}
    ids = {"calibration": [str(100000 + i) for i in range(n_per_half)],
           "test": [str(200000 + i) for i in range(n_per_half)]}
    dist_rows, counts = [], {}
    for half in ("calibration", "test"):
        for iid in ids[half]:
            for j, cell in enumerate(BENIGN):
                p = 0.004 + 0.002 * j + (0.07 if cell == "rotate_5" else 0.0)
                for k, h in enumerate(HASHES):
                    d = int(rng.binomial(64, p * (1 + 0.15 * k)))
                    dist_rows.append(dict(image_id=iid, half=half, cell=cell, stratum="benign", family="f", op="o",
                                          level=j, target_share="", mask_share="", changed_share="", hash=h,
                                          distance_bits=d))
                c = counts.setdefault((half, cell), [0, 0])
                c[0] += 1
            for cell in ALTERING:
                op, area = cell.split("_a")
                ai = AREAS.index(int(area))
                avail = 1.0
                if op == "removal":
                    avail = removal_share
                if cell == "copymove_a20":
                    avail = 0.73
                if half == "test" and cell in test_availability:
                    avail = test_availability[cell]
                c = counts.setdefault((half, cell), [0, 0])
                if rng.random() >= avail:
                    c[1] += 1
                    continue
                c[0] += 1
                for k, h in enumerate(HASHES):
                    unchanged = rng.random() < zero_share[ai] * (1 + 0.1 * k)
                    d = 0 if unchanged else int(rng.binomial(64, 0.04 + 0.012 * int(area)))
                    dist_rows.append(dict(image_id=iid, half=half, cell=cell, stratum="altering", family=op, op=op,
                                          level=area, target_share=int(area) / 100, mask_share=int(area) / 100,
                                          changed_share=int(area) / 100, hash=h, distance_bits=d))
    if poison_test:
        for r in dist_rows:
            if r["half"] == "test":
                r["distance_bits"] = 64 - r["distance_bits"]
    pair_rows = []
    for half in ("calibration", "test"):
        m = ids[half]
        for k in range(len(m)):
            for h in HASHES:
                d = int(rng.binomial(64, 0.5))
                if poison_test and half == "test":
                    d = 0
                pair_rows.append(dict(pair_id=f"{half[0]}{k:04d}", half=half, image_id_a=m[k],
                                      image_id_b=m[(k + 1) % len(m)], hash=h, distance_bits=d))
    count_rows = [dict(half=half, cell=cell, stratum="benign" if cell in BENIGN else "altering",
                       n_originals=n_per_half, n_ok=counts[(half, cell)][0], n_not_applicable=counts[(half, cell)][1])
                  for half in ("calibration", "test") for cell in BENIGN + ALTERING]
    for name, fields, rows in (("distances.csv", DIST_FIELDS, dist_rows), ("reference_pairs.csv", PAIR_FIELDS, pair_rows),
                               ("cell_counts.csv", COUNT_FIELDS, count_rows),
                               ("hashes.csv", ["image_id", "half", "item", "file", "sha256"] + list(HASHES), [])):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    meta = dict(settings=dict(script_version="synthetic sample", seed=20261029), script_sha256="synthetic sample",
                unpinned_packages=[],
                sanity=dict(reference_reread_distance_zero=dict(passed=sanity_passed),
                            hash_twice_identical=dict(passed=True)),
                outputs_sha256={n: sha256_file(out / n) for n in ("hashes.csv", "distances.csv", "reference_pairs.csv",
                                                                  "cell_counts.csv")},
                note="SYNTHETIC distances for tests and rehearsals; not experimental data")
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    return out


if __name__ == "__main__":
    make_sample(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300, int(sys.argv[3]) if len(sys.argv) > 3 else 1)
