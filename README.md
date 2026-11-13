# P1S4 Phase 1 Calibration (step 4)

Phase 1 of the Distance-vs-Accuracy experiment (protocol steps 11–15): it describes the distances of the
**calibration half**, tests whether edits move a hash more than benign changes, fixes the two decision
thresholds of each hash at α = β = 5%, and measures how firm those thresholds are. It reads **only** the
output folder of step 3 (`P1S3_Hash_Distances`): the SHA-256 of every file it reads is recomputed against
step 3's `run_metadata.json` first, and the rows of the test half are discarded while the files are read.

## Where this script sits in the experiment

The 21 steps of the experiment protocol (final version, approved 29 October 2026). Each script reads only the output of the script before it.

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
    S4["4. Partition<br/>1,000 calibration / 1,000 test<br/><b>P1S2</b>"]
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
    S8 --> S9 --> S10
  end
  subgraph D["D. Phase 1, calibration half"]
    direction LR
    S11["11. Describe distributions<br/><b>P1S4</b>"]
    S12["12. Separation P0<br/>Wilcoxon, AUC<br/><b>P1S4</b>"]
    S13["13. Thresholds at α and β<br/><b>P1S4</b>"]
    S14["14. Uncertainty<br/>bootstrap, beta-binomial<br/><b>P1S4</b>"]
    S15["15. Cell check<br/><b>P1S4</b>"]
    S11 --> S12 --> S13 --> S14 --> S15
  end
  subgraph E["E. Phase 2, test half"]
    direction LR
    S16["16. Validate thresholds"]
    S17["17. Sweep 2,145<br/>threshold pairs"]
    S18["18. Map: heatmaps,<br/>operating point"]
    S19["19. Break down by edit,<br/>area and cell"]
    S20["20. Compare hashes"]
    S16 --> S17 --> S18 --> S19 --> S20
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
  class S11,S12,S13,S14,S15 this
  class S3,S4,S5,S6,S7,S8,S9,S10 other
  class S1,S2 manual
  class S16,S17,S18,S19,S20,S21 pending
```

**Dark blue:** this repository (P1S4), protocol steps 11–15. **Light blue:** the finished scripts before it (P1S1 · P1S1_COCO_Dataset_Retriever, step 3; P1S2 · P1S2_Copy_Generator, steps 4–7; P1S3 · P1S3_Hash_Distances, steps 8–10). **Grey:** protocol documents, not scripts. **Dashed:** scripts not written yet.

## The decision rule and the two thresholds

A copy at distance *d* bits from its original (0–64) is **accepted** if *d* ≤ τ_low, **flagged** if
*d* > τ_high, and **escalated** otherwise. With a cell being one change at one level (24 benign, 15 editing):

- **F(k)**: mean, over the benign cells, of the share of copies with distance > k (false alarms).
- **G(k)**: mean, over the editing cells, of the share of copies with distance ≤ k (misses).
- **τ_high** = smallest k with F(k) ≤ α. **τ_low** = largest k with G(k) ≤ β.
- If G(0) > β, **τ_low is undefined**: more than β of the edited copies already sit at distance 0, so no
  acceptance threshold meets the target. The rule is then "flag above τ_high, escalate everything else".

Every cell weighs the same whatever its size. A cell's rate is taken over the originals that have a usable
copy in it. A cell enters F, G and the thresholds only with at least 200 usable originals in **each** half;
below that it is described, without interval or test.

## What it does

1. **Checks step 3's records.** The three CSV files it reads must match the SHA-256 that step 3 recorded;
   step 3's two sanity checks must be recorded as passed; step 3 must have run with the pinned versions;
   the copies per cell in `distances.csv` must equal `cell_counts.csv`. If any check fails the run stops
   and writes nothing.
2. **Typical distances (step 11).** Median, quartiles, 5th and 95th percentiles of the benign, edited and
   unrelated distances, pooled and per cell, the share of copies at distance 0, and the count of copies at
   each distance. Three figures per hash.
3. **Separation (step 12).** *Wilcoxon signed-rank test*, one per hash: for each original, the mean distance
   of its edited copies minus the mean distance of its benign copies; one-sided (edited greater), zero
   differences dropped, normal approximation with tie correction, level 0.05/4 = 0.0125. *AUC*: the
   probability that an edited copy lies farther from its original than a benign copy (ties count one half),
   pooled and for each editing cell against all benign copies.
4. **Thresholds (step 13).** F(k) and G(k) for k = 0…64, τ_high and τ_low, and two single-threshold
   references for comparison: the equal-error point (k minimising the absolute difference between F and G) and
   Youden's point (k maximising 1 − F − G), smallest k on ties.
5. **Uncertainty (step 14).** *Bootstrap*: 2,000 resamples of the calibration originals with replacement
   (a drawn original brings all its copies; the same resamples serve the four hashes; seed =
   `SHA-256(master seed | "phase1_bootstrap")`, first 8 bytes). Each resample recomputes the cell rates,
   F, G, both thresholds and the AUCs. Reported: the most frequent value of each threshold, its
   2.5th–97.5th percentile range and the share of resamples with τ_low undefined. *Exact intervals*:
   Clopper–Pearson 95% for each cell's rate. *Beta-binomial check*: a beta-binomial(64, a, b) fitted by
   maximum likelihood to the benign and to the edited distances (each copy weighted by 1/copies in its
   cell), and the thresholds it would give; both are reported, and marked when they differ by more than one bit.
6. **Cell check (step 15).** Every cell at the thresholds: share flagged (above τ_high), share at distance
   0, share accepted (at or below τ_low, when it exists), with exact intervals; how many points each benign
   cell adds to F; the worst benign cell and the worst editing cell named.

## Output

| File | Contents |
| --- | --- |
| `thresholds.json` | τ_high and τ_low per hash (`null` when undefined), α, β, the cells in the averages. **The only file Phase 2 takes from here** |
| `step11_summary.csv` | Summary of the distances: pooled benign, pooled edited, unrelated pairs, and each cell |
| `step11_distance_counts.csv` | Copies at each distance 0–64 for the same groups (the data behind the figures) |
| `step12_wilcoxon.csv` | The Wilcoxon test per hash |
| `step12_auc.csv` | AUC pooled and per editing cell, with bootstrap 95% intervals |
| `step13_curves.csv` | F(k) and G(k), k = 0…64 |
| `step13_thresholds.csv` | τ_high, τ_low, G(0), equal-error and Youden points |
| `step14_bootstrap.csv` | Mode and range of each threshold; share of resamples with τ_low undefined |
| `step14_bootstrap_distribution.csv` | Resamples that gave each threshold value |
| `step14_betabinomial.csv` | Fitted parameters and the thresholds they give, beside the empirical ones |
| `step15_cells.csv` | Each cell at the thresholds, with exact intervals; worst cells marked |
| `figures/step11_<hash>_distributions.png` | Where the benign, edited and unrelated distances fall |
| `figures/step11_<hash>_cumulative.png` | The same as cumulative curves |
| `figures/step13_<hash>_curves.png` | F(k) and G(k) against the threshold, with the 5% target |
| `run_metadata.json` | Settings, seeds, definitions, Python and package versions, SHA-256 of the inputs, of this script and of every output, rows of the test half discarded |

## Usage

    python3 -m venv .venv && source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    python3 -m unittest discover -s tests -v                              # self-test, no network, synthetic data
    python3 phase1_calibration.py --in ~/DVA_hashes --out ~/DVA_phase1   # IN = step-3 output folder

OUT must be a new or empty folder outside IN. Options, all recorded in `run_metadata.json`:
`--resamples N` and `--min-per-cell N` (the protocol values are 2,000 and 200; other values are for
rehearsals and tests, and the record then says `protocol_values: false`), `--no-figures`,
`--allow-unpinned` (run with package versions other than the pins; for tests only).

`tests/make_step3_sample.py OUT [originals_per_half] [seed]` writes a folder in step 3's layout filled with
**synthetic** distances, for tests and timing rehearsals. With 1,000 originals per half the full run takes
a few seconds.

## Reproducibility

Pinned versions: numpy 2.5.3, SciPy 1.18.1, matplotlib 3.11.2 (CPython 3.12); the script refuses to run with
others unless `--allow-unpinned` is given. Nothing depends on the number of cores or on the order of the
rows in the input. The same input gives byte-identical tables, thresholds and figures; only the date and the
duration in `run_metadata.json` change.

## Notes on the definitions

- "Rate ≤ target" is tested with a tolerance of 10⁻¹², so a rate that equals the target exactly counts as
  met (in floating point 1 − 19/20 is slightly above 0.05).
- Thresholds are whole bits, so the bootstrap range uses observed values: the 2.5th percentile rounded down
  and the 97.5th rounded up.
- The Wilcoxon test, the AUCs and the beta-binomial fit use the cells that are in the averages.
- The worst benign cell is the one with the largest share above τ_high; the worst editing cell is the one
  with the largest share at or below τ_low, or at distance 0 when τ_low is undefined. On a tie the first
  cell in catalogue order is named.
- The unrelated pairs are described only: each original is in two pairs, so the pairs are not independent.

## Licence

MIT, © 2026 Jose Luis del Valle.
