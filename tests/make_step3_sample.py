# Copyright (c) 2026 Jose Luis del Valle <joseluisdelvalle@gmail.com>
# Released under the MIT License (see LICENSE).
"""Build a folder in the exact layout of step 3's output, filled with SYNTHETIC distances.

No image is hashed: distances and hashes are drawn from simple random models, so the tests and rehearsals of
step 4 never touch real data. The layout, the field names and run_metadata.json follow P1S3_Hash_Distances
1.0.0. make_pinned_sample() adds a folder in the layout of step 3b (P1S3b_Pinned_Reference 1.0.0) that is
consistent with the sample's hashes.csv.

    python3 tests/make_step3_sample.py OUT_DIR [originals_per_half] [seed]   # writes OUT_DIR/step3 and OUT_DIR/pinned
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


def make_sample(out, n_per_half=300, seed=1, shift_test=False, removal_share=0.55, zero_share=(0.35, 0.25, 0.12, 0.05, 0.02),
                test_availability=None, sanity_passed=True):
    """Write a synthetic step-3 folder. shift_test=True replaces every test-half distance by another value
    (same rows, same counts), to show that step 4 uses both halves. test_availability maps a cell to the share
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
    if shift_test:
        for r in dist_rows:
            if r["half"] == "test":
                r["distance_bits"] = 64 - r["distance_bits"]
    pair_rows = []
    for half in ("calibration", "test"):
        m = ids[half]
        for k in range(len(m)):
            for h in HASHES:
                d = int(rng.binomial(64, 0.5))
                if shift_test and half == "test":
                    d = 0
                pair_rows.append(dict(pair_id=f"{half[0]}{k:04d}", half=half, image_id_a=m[k],
                                      image_id_b=m[(k + 1) % len(m)], hash=h, distance_bits=d))
    hash_rows = []
    for half in ("calibration", "test"):
        for iid in ids[half]:
            hx = {h: f"{int(rng.integers(0, 2 ** 63)) * 2 + int(rng.integers(0, 2)):016x}" for h in HASHES}
            hash_rows.append(dict(image_id=iid, half=half, item="original", file=f"originals/{iid}.png",
                                  sha256="0" * 64, **hx))
            hash_rows.append(dict(image_id=iid, half=half, item="jpeg_q90", file=f"copies/{iid}/jpeg_q90.png",
                                  sha256="0" * 64, **{h: "f" * 16 for h in HASHES}))   # a copy row: ignored
    count_rows = [dict(half=half, cell=cell, stratum="benign" if cell in BENIGN else "altering",
                       n_originals=n_per_half, n_ok=counts[(half, cell)][0], n_not_applicable=counts[(half, cell)][1])
                  for half in ("calibration", "test") for cell in BENIGN + ALTERING]
    for name, fields, rows in (("distances.csv", DIST_FIELDS, dist_rows), ("reference_pairs.csv", PAIR_FIELDS, pair_rows),
                               ("cell_counts.csv", COUNT_FIELDS, count_rows),
                               ("hashes.csv", ["image_id", "half", "item", "file", "sha256"] + list(HASHES), hash_rows)):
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


def make_pinned_sample(out, step3, seed=2, checks_passed=True):
    """Write a synthetic step-3b folder whose distances agree with step3/hashes.csv."""
    out, step3 = Path(out), Path(step3)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ref = {h: int(rng.integers(0, 2 ** 63)) * 2 + 1 for h in HASHES}
    rows = []
    with open(step3 / "hashes.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["item"] == "original":
                rows += [dict(image_id=r["image_id"], half=r["half"], hash=h,
                              distance_bits=bin(int(r[h], 16) ^ ref[h]).count("1")) for h in HASHES]
    with open(out / "pinned_distances.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "half", "hash", "distance_bits"])
        w.writeheader()
        w.writerows(rows)
    ref_fields = ["image_id", "split", "file_name", "width", "height", "license_id", "coco_url", "selection_order",
                  "jpg_sha256", "pixels_sha1", "png_sha256"] + list(HASHES)
    with open(out / "pinned_reference.csv", "w", newline="") as f:     # same columns as P1S3b 1.0.0
        w = csv.DictWriter(f, fieldnames=ref_fields)
        w.writeheader()
        w.writerow(dict(image_id="999999", split="train", file_name="000000999999.jpg", width=640, height=480,
                        license_id=1, coco_url="synthetic", selection_order=len(rows) // len(HASHES),
                        jpg_sha256="0" * 64, pixels_sha1="0" * 40, png_sha256="0" * 64,
                        **{h: f"{v:016x}" for h, v in ref.items()}))
    meta = dict(settings=dict(script_version="synthetic sample", seed=20261029), script_sha256="synthetic sample",
                unpinned_packages=[], versions_differing_from_step3=[],
                inputs=dict(step3=dict(hashes_sha256=sha256_file(step3 / "hashes.csv"))),
                checks=dict(selection_prefix_matches_full_run=checks_passed, originals=len(rows) // len(HASHES),
                            hash_twice_identical=True),
                pinned=dict(image_id="999999", hashes={h: f"{v:016x}" for h, v in ref.items()}),
                outputs_sha256={n: sha256_file(out / n) for n in ("pinned_distances.csv", "pinned_reference.csv")},
                note="SYNTHETIC sample for tests and rehearsals; not experimental data")
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    s3 = make_sample(root / "step3", int(sys.argv[2]) if len(sys.argv) > 2 else 300,
                     int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    make_pinned_sample(root / "pinned", s3)
