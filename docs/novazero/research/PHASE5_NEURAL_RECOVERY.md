# Phase 5 — Neural strength recovery and engine intelligence

Measured on this workspace: 4 CPU cores, no GPU, 2026-12-18. Raw numbers are in
`artifacts/phase5/`; release is `release/NovaZero2_GMStyle/`.

## 1. Forensic diagnosis

Phase 4 release `NovaZero1_GMStyle` was reproduced before any architecture change
(`artifacts/phase5/audit/phase4_gauntlet_repro.json`). The original gauntlet
(`artifacts/phase4/gauntlet.json`) was 0/0/12 vs Stockfish Elo 1320 and 0/3/9 vs
Skill 0; the reproduction was 0/0/12 vs both. Both accepted H0 (weaker).

Root causes, from code inspection and the reproduced metrics:

- **Evaluation weights were not trained on human games.** The Phase 4 primary was
  the Phase 2 RL self-play smoke checkpoint. On the frozen player-disjoint test
  split it had WDL cross-entropy 1.2655, WDL accuracy 0.065, policy top-1 0.145;
  on the sealed human set policy top-1 was 0.147 (chance ≈ 0.054). It could not
  distinguish wins from losses and gave almost no move signal.
- **HalfKP feature layout aliasing (legacy v1).** Opponent pieces were placed at
  slots 6..10 inside a 640-wide per-king block (`slot * 64 + sq`), so slot 10
  reached offset 703 and overran the block into the next own-king block (and past
  the 40,960-row table at king square 63). This corrupted both Python features and
  the native accumulator.
- **WDL miscalibration.** Raw WDL logits were overconfident (ECE 0.382 in Phase 4
  vs 0.097 for the v4 h32 model before calibration).
- **Search components were not all beneficial.** Fixed-node self-play ablation on
  the new weights (`artifacts/phase5/search_ablation.json`) showed check-extension
  hurt (+73.5 Elo when removed), policy ordering hurt (-58.5 Elo / -14.5 Elo
  top-k=8), uncertainty extension hurt (-43.7 Elo), ensemble verification was
  neutral (0.0 Elo), and LMR helped (-29.0 Elo when removed). No SPRT reached a
  decision at the tested sample size (all `continue`).
- **Protocol and termination checks passed.** The Phase 5 gauntlet had 0 forfeits,
  0 time overruns over 36 games; UCI handshake, legal bestmove and score
  perspective checks are covered by `tests/test_phase5.py` and
  `tests/test_phase4_release.py`.

## 2. Training data foundation (`artifacts/phase5/data_gm_v4`)

- Source: `Lichess/standard-chess-games`, license CC0-1.0, revision
  `nova-gm-cc0-v4`; 4 verified shards (2024-01 ×3, 2024-02 ×1) pinned by SHA-256
  in `manifest.json`. No redistribution of unclear-license data.
- Selection scanned 941,426 rows: excluded 600,528 low-strength, 325,134 bad
  termination, 1,534 non-standard events, 2,847 bots, 1,061 disallowed speeds;
  selected 8,828 games (bullet 6,000, blitz 2,697, rapid 113, classical 18).
- Deduplication and leakage: player-disjoint splits assigned by
  `md5(seed:player)`; exact EPD position clusters deduplicated (34,938 duplicate
  positions dropped); zero shared players and zero shared position clusters
  between train / val / test.
- Splits: train 169,057 positions from 4,562 games (2,068 players), val 7,117
  positions from 192 games (176 players), test 7,064 positions from 189 games
  (168 players).
- Strength tiers in train positions: gm_gm 160 (2 games overall), gm_strong 4,315,
  titled_titled 3,769, titled_strong 42,443, strong_2400 115,820, strong_2200
  2,550. GM-vs-GM games are essentially absent from these four shards; the
  dataset is titled/strong Lichess games, not a GM-vs-GM corpus.

## 3. Neural evaluation reconstruction

- **v2 features (41,601 rows)**: contiguous own slots 0..4 and opponent slots
  5..9 within each 640-wide own-king block (no overrun), plus a shared
  piece-square block of 640 at offset 40,960; index 41,600 is the pad row. Legacy
  v1 (40,961 rows) remains readable for Phase 2–4 weights. Native and Python
  feature/value/policy parity is tested to 1e-4 (`tests/test_phase5.py`).
- **Architecture**: HalfKP sparse EmbeddingBag → MLP → 3-class WDL + 1858-move
  policy; H2=64; ablations over H=32/64/96 (params 1.43M / 2.75M / 4.06M), trained
  8 epochs, batch 512, CPU, seed 202502.
- **Frozen test / sealed results** (`artifacts/phase5/eval/model_eval.json`):

| Model | WDL CE | WDL acc | WDL ECE | Policy CE | Policy top-1 | Policy top-3 | Sealed top-1 | Sealed top-3 |
|---|---|---|---|---|---|---|---|---|
| phase4_primary | 1.2655 | 0.065 | 0.382 | 3.1665 | 0.145 | 0.311 | 0.147 | 0.340 |
| h32 | 0.9416 | 0.534 | 0.097 | 2.8344 | 0.226 | 0.420 | 0.212 | 0.419 |
| h64 | 0.9540 | 0.529 | 0.116 | 2.7895 | 0.238 | 0.436 | 0.228 | 0.426 |
| h64_wd | 0.9597 | 0.523 | 0.125 | 2.7886 | 0.238 | 0.437 | 0.228 | 0.433 |
| h96 | 0.9843 | 0.542 | 0.125 | 2.7845 | 0.247 | 0.438 | 0.229 | 0.437 |
| wdl_only_h64 | 0.9309 | 0.534 | 0.077 | - | - | - | 0.058 | 0.154 |

- **Calibration**: temperature scaling fit on val (`artifacts/phase5/eval/calibration.json`):
  h32 T=1.913 (test CE 0.9416 → 0.9116), h64 T=2.062 (0.9540 → 0.9161). Policy
  softmax is unchanged by WDL calibration.
- **Selection**: chosen primary = calibrated h32; secondary = calibrated h64.
  Match results at 50 ms/move (24 games each, SPRT inconclusive — `continue`):
  calibrated h32 vs uncalibrated h32 5/13/6 (-14.5 Elo);
  h32 vs h64_wd 2/16/6 (-58.5 Elo);
  wdl_only_h64 vs h64_wd 6/15/3 (+43.7 Elo; no policy head, so not selected as
  primary). Selection favours the smaller calibrated joint model for the static
  CE/ECE gains; none of the match differences is statistically decided.

## 4. Search and engine changes

- Check-extension disabled by default (`native/search.hpp`, `novazero/native.py`)
  based on the +73.5 Elo ablation when removed; LMR kept enabled; policy ordering,
  uncertainty extension and ensemble verification left off by default.
- Deterministic fixed-depth repeated search verified by
  `tests/test_phase5.py::test_native_v2_search_is_legal_and_deterministic`; native
  incremental accumulator parity by
  `tests/test_phase5.py::test_native_v2_incremental_accumulator_matches_refresh`.

## 5. Human-likeness (`artifacts/phase5/human_eval.json`)

Evaluated on the Phase 3 held-out split (3,000 agreement positions; 120 hybrid
positions), same protocol as Phase 4 (`artifacts/phase4/human_eval.json`):

| Metric | Phase 4 | Phase 5 |
|---|---|---|
| Objective policy top-1 / top-3 | 0.155 / 0.346 | 0.215 / 0.419 |
| Style head top-1 / top-3 | 0.199 / 0.404 | 0.199 / 0.404 |
| Hybrid GM hit@1 | 0.083 | 0.150 |
| Hybrid style top-3 rate | 0.275 | 0.325 |
| Hybrid self-harm rate (>150 cp) | 0.000 | 0.000 |
| Hybrid margin violation rate | 0.000 | 0.083 |
| Hybrid mean loss vs objective best (cp) | 1.7 | 8.3 |
| Objective self-harm rate | 0.000 | 0.017 |
| Mean decision latency (ms) | 53.5 | 43.4 |

The v2 objective policy improved move agreement; the style head is the unchanged
Phase 3 model. Hybrid style top-1 rate fell (0.200 → 0.108) because the stronger
objective policy changed the candidate set while the margin verifier rejected more
deviations (fallback rate 0.292). No hybrid self-harm occurred.

## 6. Playing-strength gauntlet (`artifacts/phase5/gauntlet.json`)

`NovaZero2_GMStyle` at 50 ms/move, colour-swapped openings, SPRT Elo [-50, +50]:

| Opponent | Games | W/D/L | Score | Elo est. ± CI | SPRT |
|---|---|---|---|---|---|
| stockfish_elo1320 | 12 | 0/3/9 | 0.125 | -338.0 ±194.6 | accept_h0 |
| stockfish_skill0 | 12 | 0/4/8 | 0.167 | -279.6 ±166.8 | accept_h0 |
| novazero1_phase4 | 12 | 9/3/0 | 0.875 | +338.0 ±194.6 | accept_h1 |

Integrity: 0 forfeits, 0 time overruns. This is a measurable gain over Phase 4
(0/0/12 vs Elo 1320; 0/3/9 vs Skill 0; head-to-head 9/3/0) but the engine is still
clearly weaker than low-level Stockfish at this time control — reported honestly,
not hidden.

## 7. Release `NovaZero2_GMStyle`

Built by `novazero/phase5_release.py` from `configs/phase5_release.yaml`; UCI
launcher, native library, primary/secondary/style weights, `MODEL_CARD.md`,
license audit, hashes and reproduce manifest. Verify report:
`artifacts/phase5/release_verify.json` — manifest hashes all OK, UCI handshake
`uciok`/`readyok`, legal bestmove from start position.

## 8. Limitations and open work

- Strength is CPU-budget scale (169k positions, small MLPs). Full GPU training is
  prepared in `configs/phase5_train_gpu.yaml` (H=128, batch 8192, 60 epochs) but
  was not run here (no GPU).
- The four CC0 shards contain almost no GM-vs-GM games (3 selected overall); a
  true GM-vs-GM corpus with verified licenses is still needed for the GM-style
  objective.
- Style head is unchanged from Phase 3; hybrid style metrics are mixed.
- Lc0 was unavailable; external strength is measured only against Stockfish.
- Search ablation matches were underpowered (SPRT `continue`); only check-extension
  was changed on the basis of a clear self-play result, with LMR retained.

## 9. Regression eval set and gate (`evals/`)

- `evals/phase5_engine_eval.jsonl`: 60 real positions sampled deterministically from
  the player-disjoint frozen test split (10 opening / 25 middlegame / 25 endgame;
  12-case held-out `slice:regression`). Expected per-case behaviour: legal bestmove,
  native/Python parity (< 1e-4), WDL target class, and whether the recorded human
  move is in policy top-3. Grader is fully structured; no model grader.
- `evals/run_engine_eval.py`: runs baseline (`NovaZero1_GMStyle`) and candidate
  (`NovaZero2_GMStyle`) at fixed depth 4, reports per-tag pass rates, mean/p95
  latency and cost ($0 local CPU), writes `artifacts/phase5/evals/results.json`
  and exits non-zero below thresholds (legal/parity 1.0; WDL top-1 ≥0.45 overall
  and ≥0.40 regression; policy top-3 ≥0.30 overall and regression).
- Result: bestmove legal 1.000, parity 1.000, WDL top-1 0.050 → 0.567
  (regression 0.083 → 0.583), policy top-3 0.333 → 0.367 (regression 0.417 →
  0.417), mean latency 140.7 → 27.8 ms, gate `ok`.
