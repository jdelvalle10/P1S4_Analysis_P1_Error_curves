# P1S4 Analysis P1: Error Curves (step 4)

Analysis P1, error curves, of the Distance-vs-Accuracy experiment (protocol v4, steps 11–15), on **all 2,000
originals**. For
each hash it measures how the two kinds of error change as the decision distance *t* moves from 0 to 64 bits.
It also tests whether edits move a hash more than benign changes, marks reference points on the error
curves, and shows where unrelated images lie on the distance axis.

It reads exactly **two inputs**:
- the output folder of step 3 (`P1S3_Hash_Distances`);
- the output folder of step 3b (`P1S3b_Pinned_Reference`).

The SHA-256 of every file it reads is recomputed against the record of the step that wrote it, and step 3b
must have used the same step-3 run. The calibration/test labels that step 2 assigned are read and recorded,
but they play no part in any result.

> Version 2.1.0 adds one table, `step11a_ceiling_by_original` (CSV and Excel): for each original, its four
> hashes, the pinned photograph's four hashes and the four distances between them, the product of protocol
> step 11a (v4.1, 2 December 2026). To build it, the script also reads step 3b's `pinned_reference.csv`.
> Every other output is unchanged: on the 1 December 2026 data, all other tables are byte-identical to
> those of 2.0.1, and `reference_points.json` differs only in the recorded script version.
>
> Version 2.0.1 renames the script `phase1_analysis.py` to `analysis_p1_error_curves.py` (no change in
> behaviour). Version 2.0.0 follows protocol v4 (1 December 2026). Version 1.0.0 used the calibration half only and was
> never run on the real distances.

## Where this script sits in the experiment

The 21 steps of the experiment protocol (version 4.5, 10 December 2026; design approved 29 October 2026). Each script reads only the output of the scripts before it.

```mermaid
flowchart TB
  subgraph A["A. Fix the protocol before any data exists"]
    direction LR
    S1["1. Criteria table from the literature<br/><i>document</i>"]
    S2["2. Pre-register the protocol<br/><i>document</i>"]
    S1 --> S2
  end
  subgraph B["B. Build the dataset"]
    direction LR
    S3["3. Select 2,000 originals<br/>from COCO train + val<br/><b>P1S1</b>"]
    S4["4. Partition 1,000 / 1,000<br/><i>keeps splice donors and<br/>reference pairs within a group</i><br/><b>P1S2</b>"]
    S5["5. Catalogues<br/>24 benign + 15 altering cells<br/><b>P1S2</b>"]
    S6["6. Generate and store<br/>every copy<br/><b>P1S2</b>"]
    S7["7. Visual QA<br/>contact sheets<br/><b>P1S2</b><br/><i>sheets made by P1S2;<br/>inspection by the researcher</i>"]
    S3 --> S4 --> S5 --> S6 --> S7
  end
  subgraph C["C. Hash and measure"]
    direction LR
    S8["8. Hash: aHash, dHash,<br/>pHash, wHash<br/><b>P1S3</b>"]
    S9["9. Distances to the original<br/>and unrelated pairs<br/><b>P1S3</b>"]
    S10["10. Sanity checks<br/>and counts per cell<br/><b>P1S3</b>"]
    S9b["9b. Pinned photograph:<br/>distance to every original<br/><b>P1S3b</b>"]
    S8 --> S9 --> S10 --> S9b
  end
  subgraph D["D. Analysis P1: axis ceiling, all 2,000 originals"]
    direction LR
    S11["11a. Axis ceiling: unrelated pairs,<br/>pinned photograph, 32 bits<br/><b>P1S4</b>"]
  end
  subgraph E["E. Analysis P2: error curves and hash comparison, all 2,000 originals"]
    direction LR
    S11b["11b. Describe the<br/>copy distances<br/><b>P1S4</b>"]
    S11c["11c. Benign transformations<br/>per original: hashes, distance<br/>to original and to reference<br/><b>P1S4b</b>"]
    S11d["11d. Content-altering<br/>transformations per original:<br/>same, plus mask share<br/><b>P1S4b</b>"]
    S12["12. Separation P0<br/>Wilcoxon, AUC<br/><b>P1S4</b>"]
    S13["13. Error curves<br/>FPR, FNR, BER<br/>and reference points<br/><b>P1S4</b>"]
    S14["14. Uncertainty<br/>bootstrap, beta-binomial<br/><b>P1S4</b>"]
    S15["15. Cell check<br/><b>P1S4</b>"]
    S16["16. Held-out validation<br/><i>not used for now</i>"]
    S17["17. Error rates against t,<br/>four hashes together;<br/>FNR against FPR;<br/>τ_high with and<br/>without rotations<br/><b>P1S5</b>"]
    S17b["17b. FNR against the<br/>false-alarm budget α<br/><b>P1S5</b>"]
    S19["19. Break down by edit,<br/>area and cell<br/><b>P1S5</b><br/><i>Q4 not yet</i>"]
    S20["20. Compare hashes<br/>(paired)<br/><b>P1S5</b>"]
    S11b --> S11c --> S11d --> S12 --> S13 --> S14 --> S15 --> S16 --> S17 --> S17b --> S19 --> S20
  end
  subgraph F["F. Report"]
    direction LR
    S21["21. Report per hash"]
  end
  A --> B --> C --> D --> E --> F
  classDef this fill:#0b5cad,stroke:#0b5cad,color:#ffffff,stroke-width:3px
  classDef other fill:#cfe3f7,stroke:#0b5cad,color:#0b2a4a
  classDef manual fill:#eeeeee,stroke:#888888,color:#333333
  classDef pending fill:#ffffff,stroke:#999999,color:#555555,stroke-dasharray:4 3
  class S11,S11b,S12,S13,S14,S15 this
  class S3,S4,S5,S6,S7,S8,S9,S10,S9b,S11c,S11d,S17,S17b,S19,S20 other
  class S1,S2 manual
  class S16,S21 pending
```

**Dark blue:** this repository (P1S4), protocol steps 11–15. **Light blue:** the other finished scripts (P1S1 · P1S1_COCO_Dataset_Retriever, step 3; P1S2 · P1S2_Copy_Generator, steps 4–7; P1S3 · P1S3_Hash_Distances, steps 8–10; P1S3b · P1S3b_Pinned_Reference, step 9b; P1S4b · P1S4b_Benign_Transformation_Analysis, steps 11c and 11d; P1S5 · P1S5_Analysis_P2_Hash_Comparison, steps 17, 17b, 19 and 20). Step 18 was dropped in protocol v4.2. **Grey:** protocol documents, not scripts. **Dashed:** scripts not written yet, or steps not used for now.

## The error measures

A *cell* is one change at one level (24 benign, 15 editing). The positive class is an **altered** copy, and
the rule for the curves is "flag the copy as altered if its distance *d* to the original is greater than *t*".

| Measure | Definition |
| --- | --- |
| **FPR(t)**, false positive rate | Mean, over the benign cells, of the share of copies with *d* > *t* (benign copies flagged) |
| **FNR(t)**, false negative rate | Mean, over the editing cells, of the share of copies with *d* ≤ *t* (altered copies accepted) |
| **BER(t)**, balanced error rate | (FPR + FNR) / 2: a neutral summary that weighs both errors equally, although accepting an altered copy is the costlier error. FPR and FNR are always reported beside it |

- **Equal weight.** Every cell weighs the same whatever its size.
- **Denominator.** A cell's rate is taken over the originals that have a usable copy in it.
- **Minimum per cell.** A cell enters the averages only with at least **400 usable originals in the whole
  set**. Below that it is described, without interval or test.
- **Pooled shares.** Shares pooled over all copies (no equal weight) are reported alongside, but are not used
  for the reference points.
- **No accuracy.** Plain accuracy is not used, because it depends on the ratio of benign to altered copies,
  which is a design choice.

**Reference points on the curves** (smallest *t* on ties). They describe the curves; they are not claims
that a rate is achieved on new images.

| Point | Definition |
| --- | --- |
| τ_high | Smallest *t* with FPR(*t*) ≤ α (5%) |
| τ_low | Largest *t* with FNR(*t*) ≤ β (5%); **undefined** when FNR(0) > β, that is, when more than β of the altered copies already sit at distance 0 |
| Equal-error point | *t* minimising \|FPR(*t*) − FNR(*t*)\| |
| Minimum-BER point | *t* minimising BER(*t*); the same point as Youden's maximum of 1 − FPR − FNR |

**The axis ceiling** (descriptive only; it enters no error rate):

| Line | Value |
| --- | --- |
| Theoretical | 32 bits, the expected distance between any hash and a uniformly random 64-bit reference |
| Unrelated photographs | The 2,000 reference pairs of step 3 (two different originals each) |
| Pinned photograph | The distances from step 3b's pinned photograph to every original |
| Its spread | For each original taken in turn as the only reference, the mean distance to the other 1,999. This shows how much a single-photograph ceiling depends on the photograph chosen |

## What it does

1. **Checks both inputs.**
   - The four step-3 files it reads (`distances.csv`, `reference_pairs.csv`, `cell_counts.csv`,
     `hashes.csv`) and step 3b's `pinned_distances.csv` and `pinned_reference.csv` must match the SHA-256
     their steps recorded.
   - Every distance in `pinned_distances.csv` must equal the one computed from the original's hash in
     `hashes.csv` and the pinned photograph's hash in `pinned_reference.csv`.
   - Step 3's sanity checks and step 3b's checks must be recorded as passed.
   - Step 3b must have used this step 3's `hashes.csv`, and both steps must have run with the pinned versions.
   - The copies per cell in `distances.csv` must equal `cell_counts.csv`.

   If any check fails, the run stops and writes nothing.
2. **Typical distances and the axis ceiling (step 11).**
   - Median, quartiles, 5th and 95th percentiles of the benign, edited, unrelated-pair and pinned-photograph
     distances, pooled and per cell.
   - The count of copies at each distance.
   - The ceiling table above.
3. **Separation (step 12).**
   - *Wilcoxon signed-rank test*, one per hash. For each original: the mean distance of its edited copies
     minus the mean distance of its benign copies. One-sided (edited greater), zero differences dropped,
     normal approximation with tie correction, level 0.05/4 = 0.0125.
   - *AUC*: the probability that an edited copy lies farther from its original than a benign copy (ties
     count one half), pooled and for each editing cell.
4. **Error curves (step 13).**
   - FPR, FNR and BER for *t* = 0…64, pooled with equal weight and per cell, each with a 95% bootstrap interval.
   - The four reference points.
5. **Uncertainty (step 14).**
   - *Bootstrap*: 2,000 resamples of all originals with replacement. A drawn original brings all its copies,
     and the same resamples serve the four hashes. Seed = `SHA-256(master seed | "phase1_bootstrap")`,
     first 8 bytes. Each resample recomputes the cell rates, the three curves, the four reference points
     and the AUCs.
   - Reported for each point: its most frequent value, its 2.5th–97.5th percentile range, and the share of
     resamples in which it is undefined.
   - *Exact intervals*: Clopper–Pearson 95% for each cell at τ_high and τ_low.
   - *Beta-binomial check*: a beta-binomial(64, a, b) fitted to the benign and to the edited distances,
     and the thresholds it would give. Both are reported, and marked when they differ by more than one bit.
6. **Cell check (step 15).** For every cell:
   - the share above τ_high, the share at distance 0, and the share at or below τ_low (when it exists),
     with exact intervals;
   - how many points each benign cell adds to FPR at τ_high.

   The worst benign cell and the worst editing cell are named.

## Output

| File | Contents |
| --- | --- |
| `reference_points.json` | τ_high, τ_low (`null` when undefined), equal-error and minimum-BER points per hash; α, β; the cells in the averages |
| `step11_summary.csv` | Summary of the distances: pooled benign, pooled edited, unrelated pairs, pinned photograph, and each cell |
| `step11_distance_counts.csv` | Copies at each distance 0–64 for the same groups (the data behind the figures) |
| `step11_ceiling.csv` | The axis ceiling: 32 bits, unrelated pairs, pinned photograph, and the spread of single-photograph references |
| `step11a_ceiling_by_original.csv` | One row per original: COCO id; its pHash, aHash, wHash and dHash; the pinned photograph's four hashes; the four distances in bits (step 11a) |
| `step11a_ceiling_by_original.xlsx` | The same table as an Excel workbook (hashes stored as text, so leading zeros are kept), written with the Python standard library only |
| `step12_wilcoxon.csv` | The Wilcoxon test per hash |
| `step12_auc.csv` | AUC pooled and per editing cell, with bootstrap 95% intervals |
| `step13_error_curves.csv` | FPR, FNR, BER for *t* = 0…64 with 95% intervals; shares pooled by copy alongside |
| `step13_cell_curves.csv` | Each cell's error rate (FPR for benign cells, FNR for editing cells) at every *t*, with the number of errors and a 95% interval |
| `step13_reference_points.csv` | The four points with FPR, FNR and BER at each |
| `step14_bootstrap.csv` | Mode and range of each point; share of resamples in which it is undefined |
| `step14_bootstrap_distribution.csv` | Resamples that gave each value |
| `step14_betabinomial.csv` | Fitted parameters and the thresholds they give, beside the empirical ones |
| `step15_cells.csv` | Each cell at τ_high and τ_low, with exact intervals; worst cells marked |
| `figures/step11_<hash>_distributions.png` | Where the benign, edited, unrelated and pinned-photograph distances fall, with the 32-bit line |
| `figures/step11_<hash>_cumulative.png` | The same as cumulative curves |
| `figures/step13_<hash>_error_curves.png` | FPR, FNR and BER against *t*, with 95% bands, the 5% reference rate and the reference points |
| `run_metadata.json` | Settings, seeds, definitions, Python and package versions, SHA-256 of the inputs, of this script and of every output |

## Usage

    python3 -m venv .venv && source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    python3 -m unittest discover -s tests -v                    # self-test, no network, synthetic data
    python3 analysis_p1_error_curves.py --in ~/DVA_hashes --pinned ~/DVA_pinned --out ~/DVA_analysis_p1

OUT must be a new or empty folder outside both inputs. Options, all recorded in `run_metadata.json`:
- `--resamples N` and `--min-per-cell N`. The protocol values are 2,000 and 400; other values are for
  rehearsals and tests, and the record then says `protocol_values: false`.
- `--no-figures`.
- `--allow-unpinned`: run with package versions other than the pins. For tests only.

`tests/make_step3_sample.py OUT [originals_per_half] [seed]` writes `OUT/step3` and `OUT/pinned` in the
layouts of steps 3 and 3b, filled with **synthetic** data, for tests and timing rehearsals. With 1,000
originals per half and 2,000 resamples, the full run took about 6 s in a test environment.

## Reproducibility

- **Pinned versions:** numpy 2.5.3, SciPy 1.18.1, matplotlib 3.11.2 (CPython 3.12). The script refuses to
  run with other versions unless `--allow-unpinned` is given.
- **No dependence on hardware or input order:** nothing depends on the number of cores or on the order of
  the rows in the input.
- **Same input, same output:** the same input gives byte-identical tables, reference points and figures.
  Only the date and the duration in `run_metadata.json` change.

## Notes on the definitions

- **Ties with the target.** "Rate ≤ target" is tested with a tolerance of 10⁻¹², so a rate that equals the
  target exactly counts as met.
- **Whole-bit ranges.** Reference points are whole bits, so the bootstrap range uses observed values: the
  2.5th percentile rounded down and the 97.5th rounded up.
- **Curve intervals.** They are percentiles of the resampled values at each *t*. A cell left empty in a
  resample is skipped for that resample.
- **Which cells feed the tests.** The Wilcoxon test, the AUCs and the beta-binomial fit use only the cells
  that are in the averages.
- **Worst cells.** The worst benign cell has the largest share above τ_high. The worst editing cell has the
  largest share at or below τ_low, or at distance 0 when τ_low is undefined. On a tie, the first cell in
  catalogue order is named.
- **No tests on reference distances.** The unrelated pairs and the pinned-photograph distances are
  described only. Each original is in two pairs, so the pairs are not independent.
- **No held-out validation.** Protocol v4 does not use one for now. The step-2 labels are kept so that one
  can be added later without new data.

## Licence

MIT, © 2026 Jose Luis del Valle.
