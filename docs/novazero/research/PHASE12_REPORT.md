# NovaZero Phase 12 Report

Decision: **no_promotion**. Official release remains `release/NovaZero2_GMStyle/`
(Phase 5); all Phase 12 artifacts are experimental under `experimental/phase12/` and
`artifacts/phase12/`. All 977 Phase 5-11 baseline files hash-match
(`artifacts/phase12/preservation/baseline_hashes.json`, 0 mismatched, 0 missing).

## What was built

- **Audit** (`experimental/phase12/tools/audit.py` → `artifacts/phase12/audit.json`):
  root causes of the weak foundation, Phase 5 depth probe, hardware (16 CPUs, no GPU).
- **Distilled dataset** (`build_dataset.py` → `artifacts/phase12/datasets/nnue_sf10/`):
  Stockfish depth-10 cp labels for 407,451 train / 18,871 val / 7,064 test_v4 /
  7,774 test_b3 / 9,027 test_b4 rows, with manifest and leakage audit (517 train∩test_b4
  overlap disclosed).
- **Trainer and export** (`train.py`): 768 side-to-move piece-square net, unbounded ReLU,
  `.nz12` binary export; variants `main` (H=256, best val MAE 154.16 cp, Pearson 0.5537,
  sign acc 0.7084, best epoch 2), `h128`, `wdl_game`.
- **Experimental engine** (`experimental/phase12/engine/`): C++17 bitboard engine `nz12`
  with AVX2+FMA incremental NNUE accumulator, PVS alpha-beta search, UCI interface.
  Perft matches python-chess on 5 reference positions; python/numpy vs engine eval parity
  max abs diff 0.42 cp on 24 positions; fixed-node search deterministic (`c2c4` twice).
- **Benchmark and evaluation tools** (`match.py`, `evaluate.py`, `summary.py`).

## Results

| benchmark | result |
| --- | --- |
| nz12 vs Phase 5 objective, 6000 nodes (48 g) | 46-2-0, score 0.979, +668.8 ± 243.3 Elo, 0 overruns/forfeits |
| nz12 vs Phase 5 objective, 12000 nodes (48 g) | 48-0-0, score 1.000 |
| nz12 vs Phase 5 objective, 100 ms (48 g) | 47-1-0, score 0.990, 0 overruns |
| nz12 (100 ms) vs Maia 1500 (1 node), 24 g | 1-4-19, score 0.125, −338.0 ± 168.9 Elo |
| nz12 (100 ms) vs Maia 1100 (1 node), 24 g | 9-4-11, score 0.458, −29.0 ± 130.0 Elo |
| tactical subset (90 pos) | mean loss 394.9 cp, median 81, hit ≤50 cp 42.2%, blunder 27.8% |
| endgame b3/b4 (150 pos each) | mean loss 123.5 / 119.5 cp, hit 58.0% / 63.3% |
| GM identity gm_v3/gm_v4 (100 pos) | top-1 human agreement 0.29 / 0.29 |

Eval quality vs SF depth-10 (main): test_v4 MAE 183.3 cp (Pearson 0.56), test_b3 134.0
(0.47), test_b4 139.5 (0.48); endgame slice is the weakest (178-306 cp).

## Interpretation

The new C++ engine with distilled evaluation is clearly stronger than the current official
Phase 5 engine head-to-head, but it is not Grandmaster strength: it is below Maia 1100/1500
and has high blunder rates on tactical/endgame subsets. The value net lacks HalfKP/king
relations and a policy head, and CPU-only training limits scale. These are the concrete
next-step items, not claims of completion.

Machine-readable summaries: `artifacts/phase12/results_summary.json`,
`artifacts/phase12/experiment_registry.json`, `artifacts/phase12/promotion_decision.json`.

Research docs: `docs/novazero/research/phase12/` (`ROOT_CAUSE_AND_AUDIT.md`,
`DATASET_AND_TRAINING_RESEARCH.md`, `TECHNOLOGY_RESEARCH.md`,
`ARCHITECTURE_COMPARISON.md`, `GM_INTELLIGENCE_RESEARCH.md`, `SEARCH_RESEARCH.md`).
