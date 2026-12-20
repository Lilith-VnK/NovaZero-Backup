# Phase 13 — Training Methodology, Experiments and Failure Analysis

## Architecture and training recipe

- **Model** (`experimental/phase13/tools/train_hkp.py`, `NnueHKP`): `EmbeddingBag(IN+1, H, mode="sum")`
  with a zeroed padding row, then `ReLU -> Linear(H, 32) -> ReLU -> Linear(32, 1)`. Two
  perspectives (white/black) are summed inside the sparse embedding (equivalent to two
  accumulators combined before the first hidden layer). Output is cp/100; target is SF cp/100.
- **Feature modes** (`--king-buckets N` / `-1`), selected by the `.nz13` header `IN`:
  - `kb1` (`IN=1536`): side-to-move perspective x piece-slot x 64 squares (Phase 12-like).
  - `kb8` (`IN=12288`): 8 mirrored king buckets x piece-slot x 64 squares.
  - `kb64` (`IN=98304`): exact HalfKP (king square x piece-slot x 64 squares).
  - `hybrid` (`IN=1728`): 1536 piece-square rows + 2 x 8 king-region x 12 piece-type rows
    (64 features per position).
- **Optimiser**: AdamW, smooth-L1 (beta=2), cosine LR, batch 4096, seed 13, grad clip 5,
  normal N(0, 0.02) embedding init, pad row zeroed each step.
- **Export**: float32 `NZ13HKP1` file with header `[ver=1, IN, H, H2]`, scale; numpy reference
  (`load_nnue_numpy`, `forward_numpy`) agrees with torch to 1.22e-4 cp and with the native
  engine to 0.47 cp (hybrid) / 0.49 cp (kb8) on validation FENs.
- **Configs**: `configs/phase13_expanded_hyb_h128.yaml`, `..._hyb_h256.yaml`,
  `..._kb1_h256.yaml`, `..._kb8_h128.yaml`, `configs/phase13_hybrid_h128_407k.yaml`;
  `train_hkp.py --config <yaml>` loads them (CLI flags override).
- **Features cache**: `artifacts/phase13/features/{split}_{mode}_n{rows}_v3.npy` keyed by row
  count, so a rebuilt dataset cannot silently reuse stale features.

## Experiment registry (final numbers from model cards)

| variant | mode | rows | H | best ep | val MAE | val r | test_v4 | test_b3 | test_b4 | test_b4_clean | train s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 12 main (ref) | kb1-equivalent | 407,451 | 256 | — | 154.16 | 0.5537 | 183.28 | 134.01 | 139.51 | — | — |
| `hkp_h128` | kb64 | 407,451 | 128 | 1 | 172.34 | 0.369 | 207.55 | 148.37 | 154.63 | 159.25 | 63.6 |
| `hkp_h256` | kb64 | 407,451 | 256 | 1 | 172.35 | 0.371 | — | — | — | — | — |
| `hkp8_h128` | kb8 | 407,451 | 128 | 2 | 163.57 | 0.465 | 196.73 | 144.35 | 147.59 | 151.96 | 21.9 |
| `hkp8_h256` | kb8 | 407,451 | 256 | 1 | 162.93 | 0.450 | 201.03 | 136.40 | 146.92 | 150.84 | 35.7 |
| `kb8_h128_wd` | kb8 (wd .02) | 407,451 | 128 | 3 | 160.38 | 0.489 | 192.41 | 141.14 | 149.03 | 153.62 | 15.2 |
| `kb8_h64_wd` | kb8 (wd .02) | 407,451 | 64 | 4 | 160.32 | 0.497 | 191.31 | 141.98 | 148.14 | 152.76 | 13.3 |
| `kb8_h128_z` | kb8 zero-init | 407,451 | 128 | 3 | 173.59 | nan | 219.10 | 130.99 | 140.93 | 142.87 | 22.5 |
| `kb1_h256` | kb1 | 407,451 | 256 | 2 | 154.50 | 0.548 | 183.40 | 134.72 | 137.96 | 142.17 | 11.2 |
| `hyb_h128` | hybrid | 407,451 | 128 | 10 | 147.94 | 0.6256 | 165.15 | 131.18 | 133.77 | 138.17 | 35.3 |
| `exp_kb1_h256` | kb1 | 734,709 | 256 | 3 | 147.53 | 0.6226 | 166.96 | 128.39 | 131.09 | 134.15 | 19.4 |
| `exp_hyb_h256` | hybrid | 734,709 | 256 | 6 | 140.75 | 0.6557 | 157.92 | 124.90 | 129.53 | 132.68 | 42.7 |
| **`exp_hyb_h128`** | hybrid | 734,709 | 128 | 10 | **139.94** | **0.6627** | **154.51** | **124.16** | **126.79** | **130.24** | 35.3 |
| `exp_kb8_h128` | kb8 | 734,709 | 128 | 2 | 156.49 | 0.5323 | 188.45 | 134.93 | 143.54 | 146.86 | 24.3 |

Sign accuracy of the candidate on val is 0.7261 (Phase 12 main 0.6965/0.7084 definition
dependent). Validation MAE is computed on all 18,871 val rows.

## Ablation matches (48 games, 6000 nodes, colour-swapped pairs, 0 overruns/forfeits)

| match | W-D-L | score | Elo +/- 95% CI | interpretation |
| --- | --- | ---: | ---: | --- |
| `exp_hyb_h128` vs Phase 12 `nz12` | 44-4-0 | 0.958 | +544.7 +/- 171.9 | candidate vs prior candidate |
| `exp_kb1_h256` vs `nz12` | 48-0-0 | 1.000 | +791.1 +/- 50.2 | expanded data with dense features alone |
| `exp_kb8_h128` vs `nz12` | 0-6-42 | 0.0625 | -470.4 +/- 140.2 | 8-bucket sparse variant fails under play |
| `exp_hyb_h128` vs `exp_kb1_h256` | 16-14-18 | 0.479 | -14.5 +/- 83.6 | hybrid ties dense on equal data in play |
| `exp_hyb_h256` vs `exp_hyb_h128` | 16-8-24 | 0.417 | -58.5 +/- 91.7 | larger hidden not better |
| `exp_hyb_h128` vs `hyb_h128` (407k) | 18-16-14 | 0.542 | +29.0 +/- 81.2 | more data small positive, not significant |
| `kb1_h256` (407k) vs `nz12` | 19-13-16 | 0.531 | +21.7 +/- 84.9 | trainer sanity check: matches Phase 12 |
| `kb8_h128_wd` (407k) vs `nz12` | 0-0-48 | 0.000 | -791.1 +/- 50.2 | sparse kb8 overfit |
| `kb8_h128_z` (zero-init) vs `nz12` | 0-0-48 | 0.000 | -791.1 +/- 50.2 | dead-ReLU model |

**Main finding**: the dominant driver of Phase 13's strength gain is the expanded
Stockfish-depth-10 training pool (734,709 rows vs 407,451). Hybrid king-region features give
the best eval accuracy and a compact 1,728-row table, but on equal data they are statistically
equal to the dense kb1 H=256 model in play at 6000 nodes. Sparse high-cardinality king buckets
(kb8, kb64) overfit the CPU-labelled dataset and fail in search-reached positions.

## Eval-suite comparison (candidate vs Phase 12 main)

| suite | Phase 12 | Phase 13 `exp_hyb_h128` |
| --- | ---: | ---: |
| test_v4 MAE / r | 183.28 / 0.559 | 154.51 / 0.687 |
| test_b3 MAE / r | 134.01 / 0.471 | 124.16 / 0.598 |
| test_b4 MAE / r | 139.51 / 0.480 | 126.79 / 0.625 |
| test_b4_clean MAE (n=8,510) | — | 130.24 |
| tactical mean cp loss (n=90) | 394.9 | 64.9 |
| tactical loss<=50cp / blunder>200cp | 42.2% / 27.8% | 68.9% / 12.2% |
| endgame b3 mean / hit<=50 / blunder | 123.5 / 58.0% / 23.3% | 136.3 / 70.0% / 14.7% |
| endgame b4 mean / hit<=50 / blunder | 119.5 / 63.3% / 18.0% | 60.1 / 74.0% / 8.0% |
| GM identity v3 mean cp loss / top-1 agree | 248.1 / 0.29 | 60.8 / 0.36 |
| GM identity v4 mean cp loss / top-1 agree | 178.3 / 0.29 | 173.7 / 0.37 |

Source: `artifacts/phase12/evals.json`, `artifacts/phase13/evals.json`.

## Failure analysis

1. **kb64 exact HalfKP overfits** (val best at epoch 1, 172 cp; 12.6M params). 407k rows give
   too few examples per (king square, piece, target square) bucket; sparse buckets reached in
   search are untrained. Fix: low-cardinality king-region x piece-type additive features.
2. **kb8 looked acceptable on val (160 cp) but lost 0-48 in play.** OOD diagnostic on 120
   positions from those lost games (`artifacts/phase13/ood_diagnostic.json`): kb8 MAE 767.5,
   Pearson 0.57 vs dense MAE 621.5, Pearson 0.82. Search reaches positions far from the
   static SF-labelled distribution; validation MAE alone did not reveal this. Lesson: include
   a play-strength screen for any feature-table change.
3. **Zero-initialised embeddings never train** (`train_huber` stuck near 1.12, NaN Pearson,
   0-48): ReLU at zero kills gradients to embeddings. Normal N(0, 0.02) init restored learning.
4. **Bytes FENs dropped silently** in the first expanded build (162,919 rows skipped as
   invalid; see DATASET.md). Fixed by `decode_fen()`.
5. **`evaluate13.py` used the wrong feature layout** for hybrid models (default kb64 features
   paired with a 1,728-row table produced MAE 231 cp and negative Pearson). Fixed by selecting
   `set_buckets()` from the model header `IN`; rerun produced 154.5/165.2 cp MAE. Lesson:
   eval feature extraction must derive from the exported model header.
6. **Stale feature cache hazard**: cache keys previously omitted row count; after rebuilding
   the expanded dataset an old cache could be loaded. Fixed with `_n{rows}_v3` cache names.
7. **Endgame b3 mean cp loss regressed** (123.5 -> 136.3) even though hit rate (70.0% vs
   58.0%) and blunder rate (14.7% vs 23.3%) improved and p90 tail shrank (289 vs 430); the
   mean is driven by a few large misunderstandings in the 150-position sample. b4 improved
   strongly (119.5 -> 60.1). Flagged as a residual regression to monitor.
8. **Phase 12 baseline reproduction**: `kb1_h256` on 407k rows reproduces Phase 12 val MAE
   (154.5 vs 154.16) and plays it level (+21.7 +/- 84.9), confirming that the trainer/engine
   are comparable and the Phase 13 jump comes from data + features, not from a harness bug.
