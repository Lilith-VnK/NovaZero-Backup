# Phase 2 — Native NNUE evaluator and self-play reinforcement learning

Measured on this workspace: 4 CPU cores, no GPU, 2026-12-17. Raw numbers are in
`artifacts/benchmark_phase2.json` and `artifacts/rl_smoke/metrics.json`; the model hashes and
configs are recorded there too.

## Native implementation (`native/`)

- C++17 shared library (`libnovazero.so`), built by `make -C native` with
  `-O3 -march=native -mavx2 -mfma -fopenmp`; loaded from Python by `novazero/native.py` via ctypes.
- `board.hpp`: mailbox position matching the Python encoding, legal move generator (castling, en passant,
  promotions), Zobrist hash, FEN in/out, perft.
- `nnue.hpp`: dual-perspective half-king accumulator (64 king buckets x 10 slots x 64 squares = 40960
  features, 40961 with pad), incremental updates on every move (full refresh on king moves), AVX2/FMA
  feature-row updates and dense hidden/WDL forward pass, legal-move policy logits through the Lc0 1858
  index generated from the same rule as `novazero/encoding.py`.
- `search.hpp`: iterative-deepening PVS with quiescence search (check evasions, capture/promotion only),
  transposition table, MVV-LVA + killer + history move ordering, mate scores, time and node limits.
- `mcts.hpp`: PUCT MCTS self-play with root Dirichlet noise (alpha 0.3, epsilon 0.25), temperature move
  sampling for the first `temp_moves` plies, visit-distribution policy targets over all legal moves,
  game-result WDL targets, threefold/50-move/halfmove draw detection, OpenMP over games, JSONL output.
- `novazero/selfplay.py` (`configs/selfplay_smoke.yaml`) and `novazero/rl.py`
  (`configs/rl_smoke.yaml`) drive generation and training; `novazero/benchmark.py` produces this report.

## Parity against the Python Phase 1 implementation (`tests/test_native.py`)

- Perft: every depth of the 6-position suite exact and equal to Python (startpos d4 = 197281,
  kiwipete d3 = 97862, pos3 d4 = 43238, pos4 d3 = 9467, pos5 d3 = 62379, pos6 d3 = 89890).
- Legal move sets identical on castling, en passant and underpromotion positions.
- Incremental accumulator vs full refresh: max abs difference < 1e-4 over 120-ply random walks
  (the test threshold; observed differences are float rounding scale).
- Evaluation on 16 frozen-test positions: WDL max abs diff < 1e-5, cp diff < 1e-2, policy logits
  max abs diff < 1e-4 (observed 1.4e-6).
- Search: finds mate in one (`a1a8`, score 99999), depth-1 score equals best child static eval,
  returns legal moves.

## Throughput (`artifacts/benchmark_phase2.json`)

| Metric | Python Phase 1 | Native C++ | Ratio |
|---|---:|---:|---:|
| Perft (startpos) | 146,303 nodes/s (depth 3) | 23,039,563 nodes/s (depth 5) | 157x |
| Static eval cp | 37.76 us (includes 1858 policy head) | 10.69 us (WDL only) | 3.5x |
| Eval cp + 20 policy logits | 37.76 us + policy dict 227.7 us | 17.69 us | 13x vs policy dict |
| Search depth 3, 4 positions | 15,870 nodes/s (49,829 nodes, 3.14 s) | 598,677 nodes/s (33,812 nodes, 0.056 s) | 37.7x |
| Search depth 6 example | not run | 429,248 nodes / 0.503 s = 852,820 nodes/s | — |
| Self-play smoke (16 games, 32 sims, 4 threads) | — | 934 samples in 0.052 s = 17,853 samples/s | — |

The static-eval row is not like-for-like because Python computes the full policy head on every call and
the native eval path computes WDL only; the search row uses the same model weights and depth and is the
relevant engine-throughput comparison.

## Fixed-time match (`artifacts/benchmark_phase2.json` -> `fixed_time_match`)

Native C++ PVS + incremental NNUE vs Phase 1 Python PVS + numpy NNUE, same weights, 0.1 s per move,
6 openings x 2 colours, 60-ply cap:

- 12 games: native 7 wins, 0 losses, 5 draws; score 0.792; Elo +231.9 +/- 123.5.
- All 7 native wins were checkmates; 4 draws reached the 60-ply cap, 1 was repetition.
- Acceptance met ("beats the Phase 1 engine in a fixed-time match"); the sample is small and the Elo
  interval is wide.

## Self-play RL cycle (`configs/rl_smoke.yaml`, `artifacts/rl_smoke/metrics.json`)

Setup: start from `artifacts/smoke/model.pt`; 32 self-play games at 64 PUCT simulations, max 100 plies
(3,033 usable samples); supervised replay buffer = Phase 1 train split (13,426 rows), 95% of each batch;
300 steps, batch 128, AdamW lr 3e-4 cosine, 9.1 s CPU. Promotion gate uses only the frozen val split
(gate = val WDL logloss + val policy CE); the test split is read once at the end for reporting.

| Frozen split | Metric | Base | After cycle |
|---|---|---:|---:|
| val (n=2881, gate) | WDL logloss | 1.07812 | **1.07599** |
| val | policy CE | 3.01626 | **3.00831** |
| val | gate sum | 4.09438 | **4.08430** (best step 300) |
| test (n=2800, report only) | WDL logloss | 1.08037 | **1.07914** |
| test | WDL Brier | 0.23995 | **0.23919** |
| test | WDL accuracy | 0.5475 | 0.5421 |
| test | policy CE | 3.06215 | **3.05021** |
| test | policy top-1 / top-3 | 13.07% / 29.86% | 13.29% / 30.36% |

The cycle passed the gate and was promoted to `artifacts/rl_smoke/promoted/model.pt` (export
`model_export.npz`, SHA-256 `3e24926285f3053346de9a02fed3def862744b778c7a171a76898b281b24f8c2`).
The improvement is small and at smoke scale (weak base WDL near the constant prior); test accuracy
drops slightly while logloss/Brier/policy improve.

Negative result preserved: the first corrected-target cycle (24 games, 48 sims, 50% replay, 150 steps)
was rejected by the gate — val WDL logloss worsened 1.07812 -> 1.09594, gate 4.09438 -> 4.11031 —
saved in `artifacts/rl_smoke_attempt1_negative.json`. Increasing the supervised replay share to 95%
was the measured change that made the gate pass.

## Limits and next triggers

- Smoke-scale only: 20k-row dataset, H=128, 4-core CPU, no GPU; full GPU recipe still pending
  (`configs/full.yaml`, `python -m novazero.train --config configs/full.yaml` on 1x A100 80GB).
- Self-play games are weak at 64 sims and mostly decisive games are from random prior play; stronger
  evaluator + more simulations are needed before self-play can drive large gains.
- Native search omits null-move pruning, LMR, futility and singular extensions; Phase 3 can evaluate them
  against this baseline with ablations.
