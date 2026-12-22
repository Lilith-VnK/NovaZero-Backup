# NovaZero Phase 13 — Autonomous Grandmaster-Strength Development Report

Date: 2026-12-19. Host: 16 CPU, 12 GB RAM, no GPU. Official release unchanged:
`release/NovaZero2_GMStyle/` (Phase 5), verified untouched by hash manifest.

## 1. Executive summary and decision

Phase 13 audited Phase 12, found and fixed concrete data/eval defects, rebuilt the training
pool from all clean sources, built a new native NNUE engine (`experimental/phase13/engine/nz13`)
with two table layouts (king-bucket HalfKP and a compact hybrid king-region feature), and
trained/evaluated 13 model variants.

**Best candidate: `exp_hyb_h128`** — 1,728-input hybrid king-relative NNUE, hidden
[128, 32, 1], 225,601 parameters, trained 12 epochs on **734,709** Stockfish-depth-10 rows
with zero overlap against all frozen eval sets.

- Validation MAE **139.94 cp** (Phase 12 main: 154.16), Pearson **0.6627** (0.5537).
- test_v4 MAE **154.51 cp** (183.28), Pearson 0.687 (0.559); test_b3 124.16 (134.01);
  test_b4 126.79 (139.51); clean test_b4 130.24.
- Tactical (n=90): mean cp loss **64.9** (Phase 12: 394.9), blunder rate **12.2%** (27.8%).
- Endgame b4 mean cp loss **60.1** (119.5); endgame b3 hit rate 70.0% (58.0%) and blunder
  rate 14.7% (23.3%) improved, but b3 mean rose 123.5 -> 136.3 (tail-sensitive; recorded
  residual regression).
- Match results (48 games each, colour-swapped pairs, 0 overruns/forfeits):
  - vs Phase 12 `nz12`: **44-4-0** at 6000 nodes and 12000 nodes (+544.7 +/- 171.9 Elo),
    **48-0-0** at 100 ms (+791.1 +/- 50.2).
  - vs Phase 5 official objective: **44-4-0** at 6000 nodes, **47-1-0** at 100 ms.
  - vs Maia 1100 / 1300 / 1500 (24 games each, 100 ms vs official 1-node policy config):
    **24-0-0 / 22-2-0 / 22-2-0**; Phase 12 scored 0.458 / 0.354 / 0.125 against the same levels.
- Ablations show the expanded dataset is the dominant driver: dense `exp_kb1_h256` on the
  same data also beats Phase 12 48-0-0; hybrid vs dense on equal data is -14.5 +/- 83.6 Elo
  (statistically equal in play) while hybrid leads on every eval metric. Sparse kb8/kb64
  features overfit and lose in play.

**Decision: `promote_recommended`** (`artifacts/phase13/promotion_decision.json`) — all
measurable engineering gates pass; the long-term Grandmaster-strength gate is **not** met and
final production promotion requires explicit user authorization. The official release was not
modified.

## 2. Phase 12 audit (complete audit in `docs/novazero/research/phase13/AUDIT.md`)

- 867 baseline files hashed (`artifacts/phase13/preservation/baseline_hashes.json`): all
  preserved and re-verified by `python3 -m experimental.phase13.tools.summary`.
- Phase 12 main model val metrics recomputed: MAE 154.162, Pearson 0.5537, sign 0.6965
  (registry reported 0.7084 sign under a different metric definition).
- Data leakage found: Phase 12 train overlaps `test_b4` in **517** FENs and
  `gm_broadcast_v4` val in **470** (same base rows), train∩val = 0, train∩test_v4 = 0,
  train∩test_b3 = 0. `test_b4_clean.npz` (8,510 rows) removes 517 rows.
- Benchmark integrity: all 5 Phase 12 PGNs replay legally, counts/scores consistent, 0
  overruns/forfeits.
- Prior class entropy ~1.0986 (uniform); Phase 12 reported soft-label CE 0.3658 under its
  soft-target definition.

## 3. Root-cause analysis

1. **Data coverage**: Phase 12 trained on 407k positions; all other clean repository pools
   (human_dataset, gm_broadcast v1-v4, data_gm_v1) were unused in its final model. Adding
   them (+328,245 new SF-depth-10 labelled FENs; expanded pool 734,709 unique FENs) and
   removing eval-overlapping base rows improved every eval metric.
2. **Silent data drop**: `human_dataset.npz` stores FENs as numpy byte strings; naive
   `str()` produced `b'...'` and invalidated 162,919 rows. Fixed with `decode_fen()`; rebuilt
   manifest has `invalid_fen_skipped: 0`.
3. **Feature representation**: Phase 12's dense side-to-move piece-square feature table
   (1,536 rows, H=256) has weak tactical sensitivity (blunder rate 27.8%). A hybrid
   1,728-row table adding king-region x piece-type interactions and H=128 cut tactical mean
   loss 6x and blunder rate by half at lower parameter count.
4. **Sparse king buckets**: exact HalfKP (64 buckets, 98k inputs) and 8-bucket variants
   overfit 407k CPU-labelled rows (val best at epoch 1-3; kb8 0-48 in play). OOD diagnostic
   on lost-game positions showed kb8 MAE 767.5 vs dense 621.5 and Pearson 0.57 vs 0.82.
   Validation MAE alone is insufficient; play-strength screening is required.
5. **Eval feature-mode bug** (introduced and fixed in Phase 13): `evaluate13.py` initially
   extracted features with the default kb64 layout for hybrid models; corrected to derive
   mode from the model header `IN`, turning bogus MAE 231 into 154.5.
6. **Trainer hazard**: feature caches lacked row counts and could be stale after dataset
   rebuilds; cache names now include `_n{rows}_v3`.

## 4. Research and architecture comparison

Detailed design record: `docs/novazero/research/phase13/RESEARCH_AND_DESIGN.md`.

External references consulted for design decisions:

- Stockfish NNUE incremental accumulator design and feature transformers:
  https://chessprogramming.org/Stockfish_NNUE ,
  https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html
- Maia human-like move model and strength/behavior separation:
  https://arxiv.org/abs/2006.01855 ,
  https://www.microsoft.com/en-us/research/project/project-maia/technical-deep-dive/
- Maia-2: https://arxiv.org/abs/2409.20553
- Gumbel/Gumbel-AlphaZero-style search (retained reference, not implemented this phase):
  https://openreview.net/forum?id=bERaNdoegnO

Design conclusions (evidence-based):

- Two perspective accumulators with full refresh on king move and delta add/remove otherwise
  give exact incremental evaluation (verified identical to fresh eval, including castling).
- Hybrid feature (piece-square + king-region x piece-type additive) gives the best accuracy
  per parameter and row count; expressed as two table modes in one engine binary selected by
  the model header.
- Hidden [128, 32] with H=128 performed better than H=256 on equal data (H=256 vs H=128
  ended 16-8-24, -58.5 +/- 91.7 Elo from H=256's perspective).
- Search and board code inherited from Phase 12; only a negative-shift UB in `search.hpp`
  (`-1 << 28` -> `-(1 << 28)`) was fixed. Check extension status/other options unchanged
  (kept off by default from Phase 5/12 decisions). No new search feature was added — the
  primary mission was architecture/data, and search changes were not evidenced as needed.

## 5. Dataset notes

See `docs/novazero/research/phase13/DATASET.md`. Manifest:
`artifacts/phase13/datasets/expanded_sf10/manifest.json`; hashes:
`artifacts/phase13/manifests/hashes.json` (108 files). Teacher: Stockfish 19 binary
`tools/stockfish/stockfish/stockfish-linux-x86-64-universal` SHA-256
`0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19`, depth 10, 1 thread,
side-to-move scores clipped +/-1500 cp.

## 6. Training methodology, experiments and ablations

See `docs/novazero/research/phase13/TRAINING_AND_ABLATIONS.md` for the full registry table,
configs, hyperparameters and failure analysis. Configs: `configs/phase13_expanded_hyb_h128.yaml`,
`phase13_expanded_hyb_h256.yaml`, `phase13_expanded_kb1_h256.yaml`,
`phase13_expanded_kb8_h128.yaml`, `phase13_hybrid_h128_407k.yaml`; `train_hkp.py --config`
loads them. Model checkpoints and exported weights are under `artifacts/phase13/models/`;
each `model_card.json` records export SHA-256 and numpy/torch agreement.

## 7. Benchmarks and performance

See `docs/novazero/research/phase13/BENCHMARKS.md` for full tables, methodology and integrity
checks (864 games across all Phase 13 PGNs replay legally, 0 illegal moves, 0 overruns,
0 forfeits). At 6000 nodes candidate average move time is 5.4-7.1 ms, at 12000 nodes 10.3 ms,
at 100 ms it averages 78.8-88.5 ms. All matches are CPU-only on the same host.

## 8. Reproducibility

```bash
# build engine
make -C experimental/phase13/engine
# verify native parity, determinism, perft, dataset manifest and baseline preservation
python3 -m pytest -q tests/test_phase13.py
# rebuild expanded dataset (uses SF depth 10, ~4 min)
python3 -m experimental.phase13.tools.build_expanded
# train candidate (config file)
python3 -m experimental.phase13.tools.train_hkp --config configs/phase13_expanded_hyb_h128.yaml
# eval suites
python3 -m experimental.phase13.tools.evaluate13 \
  --model artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13 \
  --model-name exp_hyb_h128 --out artifacts/phase13/evals.json
# benchmarks and ablations
MODEL_NAME=exp_hyb_h128 bash experimental/phase13/tools/run_benchmarks.sh
bash experimental/phase13/tools/run_ablations.sh
# machine-readable summaries, hashes and baseline verification
python3 -m experimental.phase13.tools.hashes
python3 -m experimental.phase13.tools.summary
```

## 9. Promotion decision

See `artifacts/phase13/promotion_decision.json`. Gates met: reproducible implementation,
tests, correctness, leakage handled, controlled benchmarks, statistically credible results,
improvement across budgets/opponents, tactical and b4 endgame not regressed, runtime
stability, practical advantage over Phase 5. Gate not met: Grandmaster-level strength claim
(no calibrated strong-anchor rating; GM-identity top-1 agreement 0.37; no policy head).
Residual open item: endgame b3 mean cp loss regression (+12.8 cp) though hit/blunder rates
improved. Production promotion is not performed; the Phase 5 release stays official pending
user authorization.

## 10. Files delivered

- Engine: `experimental/phase13/engine/{Makefile,board.hpp,nnue.hpp,search.hpp,uci.cpp}`,
  binary `nz13`.
- Tools: `experimental/phase13/tools/{audit,build_expanded,train_hkp,evaluate13,diag_ood,summary,hashes}.py`,
  `run_sweep.sh`, `run_expanded_train.sh`, `run_benchmarks.sh`, `run_ablations.sh`.
- Tests: `tests/test_phase13.py`.
- Configs: `configs/phase13_*.yaml`.
- Artifacts: `artifacts/phase13/{audit.json, evals.json, evals_hyb_h128.json,
  promotion_decision.json, results_summary.json, experiment_registry.json,
  preservation/baseline_hashes.json, datasets/..., models/..., benchmarks/..., manifests/hashes.json}`.
- Docs: `docs/novazero/research/PHASE13_REPORT.md`,
  `docs/novazero/research/phase13/{AUDIT,RESEARCH_AND_DESIGN,DATASET,TRAINING_AND_ABLATIONS,BENCHMARKS}.md`.
