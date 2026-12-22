# Phase 6 — Neural training, GM data recovery and strength validation

Measured on this workspace: 16 CPU cores, no GPU, 2026-12-18. Raw numbers are in
`artifacts/phase6/`; the official release remains `release/NovaZero2_GMStyle/`
(Phase 5). Phase 5 is not considered proof that the Grandmaster target was reached.

## 1. Phase 5 preservation and baseline

- `release/NovaZero2_GMStyle/` and `artifacts/phase5/` (release verify, gauntlet,
  human eval, engine eval, data splits, models, logs) are untouched.
- `artifacts/phase5/v4/ablations/` was not deleted; its provenance is recorded in
  `artifacts/phase6/check_phase5_analysis.json` and remains on disk.
- Phase 5 release (`weights/nnue_primary.npz`, calibrated H32, v4 frozen test CE
  0.9116, policy top-1 0.2255, engine-eval WDL top-1 0.567) is the official baseline
  for every Phase 6 comparison.
- Phase 5 gauntlet re-analysis (`artifacts/phase6/check_phase5_analysis.json`,
  36 games): W9 D10 L17; weakness categories: tactical losses 3, positional 14,
  endgame 5, middlegame 12, time forfeits 0.

## 2. Code audit

- `novazero/board.py`: `uci_to_move` no longer special-cases a 4/5 character
  fixture; it parses any valid UCI move, validates the optional promotion suffix
  (single character in QRBN), and resolves castling written with the king's
  destination or the rook's square using the board, not square index 4.
  Castling-right updates use named home squares (`E1/E8/A1/H1/A8/H8`), with no
  fixture special case.
- `evals/run_engine_eval.py`: import path cleanup at line 23; CLI runs and produces
  structured gates (`--baseline --candidate --out --depth`).
- **New finding during Phase 6 matches**: the legacy v1 style/NNUE evaluators
  (`novazero/style.py`, `novazero/model_eval.py`) indexed embedding rows with
  features ≥ 40960 produced by the legacy slot layout (own king on the opponent's
  back rank), crashing the UCI engine with `IndexError: index 40963 is out of bounds
  for axis 0 with size 40961`. Training already masked `features < NUM_FEATURES_PADDED - 1`;
  both runtime evaluators now apply the same mask (valid rows `< emb.shape[0] - 1`).
  Regression test: `tests/test_phase6.py::test_style_and_model_eval_mask_out_of_range_legacy_features`.
  The Phase 6 v2 feature space (41601 rows, indices < 41600) is unaffected.
- **Training verification fix**: `novazero/train.py` crashed when writing the model card for Phase 6 union/broadcast manifests (`KeyError: 'config'`). `build_data_card` now supports union (`revision`/`counts`), GM broadcast (`dataset`/`sources.files`) and legacy (`config.dataset_id`/`parquet_sha256`) manifests; regression test in `tests/test_phase6.py`. Verified with a 5-step real-data smoke on `artifacts/phase6/union_v3` (407,451 train / 18,871 val rows; metrics in `artifacts/phase6/verification/union_h64_5step_smoke_metrics.json`).
- The historical Phase 5 release copy of `novazero/board.py` was left as shipped.

## 3. GPU training validation

- Config `configs/phase5_train_gpu.yaml` was validated end to end:
  dataset/split provenance checked (zero leakage vs eval), seed 202503, model
  init, checkpoint save/recovery, AMP request (inactive on CPU), and logged
  metrics (`artifacts/phase6/validation/gpu_config_validation.json`).
- Validation run on this CPU-only workspace (`artifacts/phase6/gpu_full_train.log`):
  device cpu, 5,581,765 params, 169,057 train / 7,117 val rows, 60 epochs,
  1,260 steps, 226.1 s; final validation WDL log-loss 0.9929, accuracy 0.5242,
  policy top-1 0.2094 (best val at epoch 6, step 147), export
  `artifacts/phase5/models_gpu/h128/model_export.npz`.
- **Full-scale GPU run was not executed** (no GPU available here). Exact command
  on an A100-class GPU: `python3 -m novazero.train --config configs/phase5_train_gpu.yaml`
  (set `device: cuda`; expect mixed precision, ~6 GB weights/optimizer for H128).
- Phase 6 CPU training configs (seed 202606, batch 4096, 6 epochs, lr 0.0015,
  cosine warmup 3%, checkpoint every 50 steps) produced the models evaluated below.
  Sealed test sets were never used for hyperparameter or model selection.

## 4. GM data recovery

Source: Lichess Broadcasts Dataset (`Lichess/tournament-chess-games`,
revision `03e83b60448d1e648f84186c08a2763bac628cdd`, CC-BY-SA-4.0, attribution
Lichess; source parquet files remain outside the repository and are not
redistributed).

- **`artifacts/phase6/gm_broadcast_v2/`**: 2,253 verified GM-vs-GM standard games
  selected from 44,638 audited GM-vs-GM rows (both PGN headers WhiteTitle=GM and
  BlackTitle=GM at game time; FIDE IDs recorded when present, 30,035 rows; legal
  PGN/result checks). Splits: train 85,917 rows / 1,103 games, val 4,023 / 53,
  test 3,567 / 47; 0 player, game-hash, FEN or cluster overlap.
- **`artifacts/phase6/gm_broadcast_v3/`**: class caps (classical 4,000,
  rapid 4,000, blitz 3,500, bullet 9 due to source shortage, unspecified 1,800)
  with a 600k-position budget selected 6,455 games; after player-disjoint
  filtering and extraction, splits hold 3,451 games / 261,921 positions:
  train 242,393 rows / 3,192 games, val 11,754 / 153, test 7,774 / 106;
  0 player/FEN/game-hash/cluster overlap. Filters: min 20 / max 200 plies,
  allowed results, excluded unfinished terminations, 303 illegal PGNs and 286
  duplicate games dropped; player-disjoint split dropped 2,987 conflicting games.
- Player metadata recorded in the manifest/audit: title at game time, FIDE ID when
  provided, names, event, date, time control class, verification status, PGN
  quality. Purpose masks (deterministic heuristic curriculum tags):
  positional, tactical, strategic, gm_style, policy, wdl.
- **Union dataset `artifacts/phase6/union_v3/`**: v4 + GM v3, leakage-cleaned
  against both domains' val/test clusters and deduplicated FENs:
  train 407,451 rows (v4 168,737 kept from 169,057 after dropping 320 blocked-cluster
  rows; GM 238,714 kept from 242,393 after dropping 307 blocked-cluster and 3,372
  duplicate FENs), val 18,871 rows; all 8 leakage checks 0; `clean: true`.

## 5. Neural evaluation (frozen test sets, temperature fit on val only)

WDL CE / accuracy and policy top-1/top-3 on the frozen GM-v3 test set and the v4
test set (`artifacts/phase6/neural_eval.json`, log
`artifacts/phase6/logs/neural_eval.log`). Phase 5 models see no GM draw signal and
fit T → 10000 (uniform CE 1.0986) on GM domains because v4 is bullet-heavy with
few draws.

| Model | GM-v3 test CE | GM-v3 acc | GM-v3 pol top1 | v4 test CE | v4 pol top1 |
|---|---:|---:|---:|---:|---:|
| Phase 5 release H32 | 1.0986 | 0.2938 | 0.1648 | 0.9117 | 0.2255 |
| GM-v2 H32 | 1.0430 | 0.4633 | 0.1307 | 1.0986 | 0.1614 |
| GM-v3 H64 | 1.0737 | 0.4302 | 0.1349 | 1.1092 | 0.1675 |
| GM-v3 H128 | 1.0636 | 0.4305 | 0.1429 | 1.1046 | 0.1753 |
| union H64 | 1.0872 | 0.3853 | 0.1636 | 0.9720 | 0.2051 |
| union H128 | 1.0810 | 0.4003 | 0.1778 | 1.0118 | 0.2361 |

- GM-only models predict GM WDL much better than Phase 5 on GM positions, but
  degrade to uniform-like CE on v4; union models trade accuracy between domains.
- Joint training beats WDL-only on policy at no WDL cost (gm_v2 H64: policy top-1
  0.1365 vs 0.055; WDL CE 1.0412 vs 1.0434). Seed variance (gm_v2 H64): CE 1.0412
  vs 1.0368, policy top-1 0.1365 vs 0.1413.
- Calibration (temperature on val, `artifacts/phase6/eval/calibration_union.json`,
  `calibration_gm.json`): union H64 T=2.020 (val CE 1.0898 → 1.0484), union H128
  T=2.195 (1.1037 → 1.0497), gm_v2 H128 T=1.090, gm_v3 H128 T=1.145, gm_v3 H64 T=0.847.
- Structured engine eval vs Phase 5 (`evals/run_engine_eval.py`, 60 frozen cases):
  - union_h128: WDL top-1 0.383 vs Phase 5 0.567, policy top-3 0.433 vs 0.367,
    legality/parity 1.0, 27.6 ms; fails shipping gate (WDL threshold 0.45).
  - union_h64: WDL top-1 0.433 vs Phase 5 0.567, policy top-3 0.383 vs 0.367,
    legality/parity 1.0, 42.0 ms mean; fails WDL gate (below 0.45).
  - Neural metrics are not playing strength; these are structured evaluator checks.

## 6. Style experiments

StyleNet trained on GM-v3 positions (`configs/phase6_style_gm_v3.yaml`, 200k
positions, 6 epochs, seed 202606; `artifacts/phase6/style_gm_v3/style_net.npz`)
evaluated on frozen splits (`artifacts/phase6/style_eval.json`):

| Model | GM-v3 policy CE / top-1 | GM-v2 CE / top-1 | human CE / top-1 | type acc GM-v3 |
|---|---:|---:|---:|---:|
| Phase 3 style (official) | 3.168 / 0.1405 | 3.152 / 0.1480 | 2.821 / 0.2071 | 0.639 |
| GM-v2 style | 3.096 / 0.1378 | 3.090 / 0.1441 | 2.899 / 0.1771 | 0.628 |
| GM-v3 style | 3.036 / 0.1501 | 3.025 / 0.1539 | 2.842 / 0.1945 | 0.752 |

GM-v3 StyleNet improves GM-v3 policy CE/top-1 and type accuracy over Phase 3,
but is slightly worse on the Phase 3 human dataset (CE 2.842 vs 2.821).
In engine play (6000 nodes/move, 48 games, Phase 5 weights + GM-v3 style vs
Phase 5 weights + Phase 3 style): W6 D32 L10, score 0.458, Elo -29.0 ± 56.5,
post-hoc SPRT accept_h0 (no strength gain; safety margin appears to clip the
style differences). Style head remains an experimental GM model, not promoted.

## 7. Search and neural integration ablation

Controlled ablation (`configs/phase6_search_ablation.yaml`,
`artifacts/phase6/search_ablation.json`, 12 openings × 8 games = 96 games per
variant, Phase 5 release weights, SPRT bounds ±2.944 at Elo ±10):

- nodes 12000: no_lmr W4 D52 L40, -137.0 ± 45.6, LLR -4.53, accept_h0 (LMR helps);
  check_extension W16 D44 L36, -73.5 ± 51.3, LLR -2.13, continue;
  policy_ordering W16 D48 L32, -58.5 ± 49.1, LLR -1.84, continue;
  policy_topk8 W20 D44 L32, -43.7 ± 51.2, LLR -1.28, continue.
- nodes 6000 depth 4: verify_ensemble W16 D68 L12, +14.5 ± 37.5, LLR +0.79,
  continue (inconclusive, not adopted); uncertainty_extension W8 D40 L48,
  -154.1 ± 53.8, LLR -3.95, accept_h0; check_extension W12 D64 L20, -29.0 ± 40.0,
  LLR -1.38, continue.
No tested option beat the Phase 5 search defaults; defaults kept (LMR on,
check_extension off, policy ordering off, neural integration unchanged).

## 8. Strength benchmark: Phase 6 union_h64 vs Phase 5 release

Candidate selection at 6000 nodes/move, 48 games each vs Phase 5 release (matched
openings/colours, fixed sample, SPRT computed post-hoc with observed draw rate,
Elo bounds ±50, α=β=0.05):

| Candidate | W/D/L | Score | Elo ± 95% CI | Post-hoc SPRT | Forfeits / overruns |
|---|---:|---:|---:|---|---|
| union_h64 | 16/28/4 | 0.625 | +88.7 ± 62.4 | LLR 8.58 accept_h1 | 0 / 0 |
| union_h128 | 13/23/12 | 0.510 | +7.2 ± 70.9 | LLR 0.56 continue | 0 / 0 |
| gm_v3_h128 | 6/26/16 | 0.396 | -73.5 ± 66.2 | LLR -6.45 accept_h0 | 0 / 0 |

union_h64 selected as the Phase 6 candidate (best selection result; also best
engine-eval WDL among union candidates). Final multi-time-control validation
below is a fresh 48-game sample per time control (SPRT post-hoc, Elo ±50 bounds):

| Time control | W/D/L | Score | Elo ± 95% CI | Post-hoc SPRT (LLR) | Forfeits / overruns | mean / max ms |
|---|---:|---:|---:|---|---|---:|
| 6000 nodes/move | 15/30/3 | 0.625 | +88.7 ± 58.6 | accept_h1 (9.63) | 0 / 0 | 25.6 / 77.3 |
| 12000 nodes/move | 6/31/11 | 0.448 | -36.3 ± 58.2 | accept_h0 (-4.28) | 0 / 0 | 33.8 / 83.5 |
| 50 ms/move | 11/23/14 | 0.469 | -21.7 ± 70.9 | continue (-1.69) | 0 / 0 | 41.3 / 81.8 |
| 100 ms/move | 11/21/16 | 0.448 | -36.3 ± 73.8 | continue (-2.60) | 0 / 0 | 67.9 / 125.6 |

- The 6000-node result reproduced the selection match score exactly (selection:
  16/28/4, 0.625, +88.7 ± 62.4; fresh sample: 15/30/3, 0.625, +88.7 ± 58.6).
  At higher node budgets and wall-clock time controls, the advantage disappears or
  reverses (12000 nodes accept_h0; 50/100 ms inconclusive-to-negative).
- Descriptive pool over the four fresh 48-game matches (192 games, not an
  independent SPRT): 43/105/44, score 0.497, ~0 Elo, 0 forfeits/overruns.
- A movetime-20 ms trial (`final_union_h64_movetime20.json`) is **invalid**: the
  legacy style-evaluator crash killed one engine process and the Python engine
  averaged 23.8 ms/move against a 20 ms budget (24 timing overruns). It is
  superseded by the 50/100 ms runs after the masking fix.
- External anchor at 50 ms/move (Phase 6 union_h64 vs Stockfish, 24 games each):
  Elo 1320 W/D/L 0/2/22, score 0.042, Elo -544.7 ± 240.5, post-hoc accept_h0
  (LLR -6.92); Skill 0 W/D/L 0/4/20, score 0.083, Elo -416.6 ± 169.5, post-hoc
  accept_h0 (LLR -6.93); 0 forfeits, 0 overruns. Phase 5 gauntlet sample against
  the same anchors scored 0.125 and 0.167 over 12 games each; the Phase 6 sample
  is smaller in points and remains far below Stockfish.

Weakness categories for union_h64 (fresh matches; reference Phase 5 NNUE,
tactical swing = static eval drop ≥ 300 cp for the mover; openings first 24
plies, endgame ≤ 12 non-king material or ply ≥ 80):

| Match | Tactical losses | Positional losses | Endgame losses | Midgame losses | Opening losses | Black / White losses | Time forfeits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6000 nodes | 0 | 3 | 1 | 2 | 0 | 3 / 0 | 0 |
| 12000 nodes | 2 | 9 | 3 | 8 | 0 | 9 / 2 | 0 |
| 50 ms | 1 | 13 | 5 | 9 | 0 | 6 / 8 | 0 |
| 100 ms | 1 | 15 | 5 | 11 | 0 | 10 / 6 | 0 |
| vs SF Elo 1320 | 0 | 22 | 5 | 17 | 0 | 11 / 11 | 0 |
| vs SF Skill 0 | 1 | 19 | 9 | 11 | 0 | 11 / 9 | 0 |

Category scores (share of points in games classified tactical / positional /
endgame): 6000 nodes 1.00 / 0.79 / 0.59; 12000 nodes 0.50 / 0.31 / 0.42;
50 ms 0.50 / 0.43 / 0.54; 100 ms 0.50 / 0.40 / 0.55. Losses concentrate in
positional/middlegame classification (the static-eval classifier calls
non-tactical blunders positional) and black-side losses at 12000 nodes; no time
forfeits were recorded. Against Stockfish, losses are overwhelmingly positional
in this classifier, with middlegame terminations at Elo 1320 and endgame
terminations at Skill 0.

Weakness analysis (`novazero/phase6_benchmark_analysis.py`, reference Phase 5 NNUE,
tactical swing = static eval drop ≥ 300 cp for the mover): see
`artifacts/phase6/benchmark_analysis/`. Openings are the first 24 plies, endgame
≤ 12 non-king material or ply ≥ 80, otherwise middlegame.

Weakness analysis (`novazero/phase6_benchmark_analysis.py`, reference Phase 5 NNUE,
tactical swing = static eval drop ≥ 300 cp for the mover): see
`artifacts/phase6/benchmark_analysis/`. Openings are the first 24 plies, endgame
≤ 12 non-king material or ply ≥ 80, otherwise middlegame.

## 9. Promotion decision

- **Official release: no promotion.** `release/NovaZero2_GMStyle/` (Phase 5)
  remains the official release. Evidence: union_h64 fails the structured engine
  eval WDL gate (0.433 < 0.45; Phase 5 baseline 0.567); playing strength across
  time controls is mixed (6000 nodes +88.7 ± 58.6 accepted_h1, reproducible, but
  12000 nodes -36.3 ± 58.2 accept_h0 and 50/100 ms -21.7/-36.3 Elo, SPRT
  continue); it scores lower against Stockfish anchors than the Phase 5 sample.
  This is not sufficient evidence of a reproducible strength gain.
- **Retained as experimental checkpoint (not release):** `union_h64` calibrated
  weights (`artifacts/phase6/models_calibrated/union_h64/model_export.npz`),
  because the GM-aware union data measurably improves GM-v3 WDL prediction over
  Phase 5 (CE 1.0986 → 1.0872, accuracy 0.2938 → 0.3853) and policy top-3 in
  the structured eval (0.383 vs 0.367); these neural gains do not translate into
  a reliable playing-strength gain, and Phase 5 remains better on the v4 domain
  (CE 0.9117 vs 0.9720) and WDL top-1.
- **Style head:** GM-v3 StyleNet (`artifacts/phase6/style_gm_v3/style_net.npz`)
  stays experimental; offline GM policy/type metrics improved but the 48-game
  style match was accept_h0 against the Phase 3 style head and human-set CE did
  not improve.
- **Search options:** no option promoted; LMR stays on, check_extension and
  policy ordering stay off, verify_ensemble stays inconclusive.
- Machine-readable decision: `artifacts/phase6/promotion_decision.json`.

## 10. Open items

- No GPU run: all Phase 6 neural models are CPU-scale (6 epochs). Full-scale GPU
  training command: `python3 -m novazero.train --config configs/phase5_train_gpu.yaml`
  (or a Phase 6 union GPU config using `artifacts/phase6/union_v3`).
- GM-vs-GM bullet data is essentially absent from the CC-BY-SA source (9 games);
  GM classical/rapid/blitz are covered, player title/FIDE metadata is from PGN
  headers.
- Val/test variance is visible across GM models; larger validation and multiple
  seeds are needed before trusting small differences (e.g. gm_v2 H32 leader).
- Human-likeness of the GM style head was not re-measured in engine play beyond
  policy/type offline metrics and the 48-game style strength match.
- Strengths remain far below Stockfish anchors; tactical losses are near-zero in
  the sampled games but positional/endgame categories dominate losses.
