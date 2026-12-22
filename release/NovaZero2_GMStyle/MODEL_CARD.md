# Model card — NovaZero2_GMStyle

Phase 5 release candidate built 2026-12-18T03:41:12+00:00.

## Architecture

- Features: 41601 (corrected HalfKP slots 0..4/5..9 + shared piece-square block of 640; 41600 used + 1 pad)
- Hidden: H=32, H2=64; heads: 3-class WDL and 1858-move policy
- Native: C++17 alpha-beta PVS with transposition table, quiescence, LMR, killers/history; incremental AVX2 NNUE accumulator
- Hybrid: objective search plus optional style-guided root selection with cp-margin verification

## Weights

- primary: `weights/nnue_primary.npz` sha256 `911d0d694bd3ad8adff92ec6a44a2f78f4510c5d9f8d6c6fd8adcd0018e8a9f7`
- secondary: `weights/nnue_secondary.npz` sha256 `697c421e88482d0fa7ff0d2bf1aad87e0c68a1bb8f975560414dd8e0f98bff4f`
- style: `weights/style_head.npz` sha256 `f48876852cb538387ae73d455cf8dee632491b52e7b40348854203bd73c25140`

## Training data

- Lichess/standard-chess-games CC0-1.0, revision nova-gm-cc0-v4 (4 shards, 2024-01/2024-02), player-disjoint splits
- Manifest: artifacts/phase5/data_gm_v4/manifest.json
- Search ablation and selection matches: artifacts/phase5/search_ablation.json, artifacts/phase5/select_matches.json

## Evaluation

Frozen player-disjoint test split (n=7064) and Phase 4 sealed human set:

| Model | WDL CE | WDL acc | WDL ECE | Policy CE | Policy top-1 | Policy top-3 | Sealed top-1 | Sealed top-3 |
|---|---|---|---|---|---|---|---|---|
| phase4_primary | 1.2655 | 0.065 | 0.382 | 3.1665 | 0.145 | 0.311 | 0.147 | 0.340 |
| h32 | 0.9416 | 0.534 | 0.097 | 2.8344 | 0.226 | 0.420 | 0.212 | 0.419 |
| h64 | 0.9540 | 0.529 | 0.116 | 2.7895 | 0.238 | 0.436 | 0.228 | 0.426 |
| h64_wd | 0.9597 | 0.523 | 0.125 | 2.7886 | 0.238 | 0.437 | 0.228 | 0.433 |
| h96 | 0.9843 | 0.542 | 0.125 | 2.7845 | 0.247 | 0.438 | 0.229 | 0.437 |
| wdl_only_h64 | 0.9309 | 0.534 | 0.077 | - | - | - | 0.058 | 0.154 |

## WDL calibration

- h32: temperature T=1.913 (val CE 1.0270 -> 0.9567; test CE 0.9416 -> 0.9116)
- h64: temperature T=2.062 (val CE 1.0547 -> 0.9656; test CE 0.9540 -> 0.9161)
- h64_wd: temperature T=2.035 (val CE 1.0521 -> 0.9654; test CE 0.9597 -> 0.9194)
- h96: temperature T=2.118 (val CE 1.0694 -> 0.9702; test CE 0.9843 -> 0.9274)
- wdl_only_h64: temperature T=1.832 (val CE 1.0155 -> 0.9580; test CE 0.9309 -> 0.9119)

## Playing-strength matches

Time control: {'mode': 'movetime', 'movetime_ms': 50}

| Opponent | Games | W/D/L | Score | Elo est. ± CI | SPRT | Forfeits | Overruns |
|---|---|---|---|---|---|---|---|
| stockfish_elo1320 | 12 | 0/3/9 | 0.125 | -338.0 ±194.6 | accept_h0 | 0 | 0 |
| stockfish_skill0 | 12 | 0/4/8 | 0.167 | -279.6 ±166.8 | accept_h0 | 0 | 0 |
| novazero1_phase4 | 12 | 9/3/0 | 0.875 | +338.0 ±194.6 | accept_h1 | 0 | 0 |

## Human-likeness (Phase 3 held-out split)

- Style top-1/top-3: 0.199 / 0.4036666666666667
- Objective policy top-1/top-3: 0.215 / 0.4186666666666667
- Source: artifacts/phase5/human_eval.json

## Search component ablation (fixed node budget self-play)

Source: `artifacts/phase5/search_ablation.json`

- nodes12k / no_lmr: +12=20-16 (Elo -29.0 ±75.1, SPRT continue)
- nodes12k / no_check_extension: +16=26-6 (Elo +73.5 ±66.2, SPRT continue)
- nodes12k / policy_ordering: +4=32-12 (Elo -58.5 ±55.9, SPRT continue)
- nodes12k / policy_ordering_topk8: +8=30-10 (Elo -14.5 ±60.2, SPRT continue)
- nodes6k_depth4 / verify_ensemble: +8=32-8 (Elo -0.0 ±56.7, SPRT continue)
- nodes6k_depth4 / uncertainty_extension: +6=30-12 (Elo -43.7 ±59.9, SPRT continue)

## Intended use

- Research and evaluation of hybrid neural chess engines.
- UCI play against other engines and analysis of its human-like style mode.

## Out of scope

- Tournament or commercial distribution without a project LICENSE and independent strength testing.
- Claims of grandmaster-level playing strength: CPU-budget training on 4 CC0 shards is small-scale.

## Limitations

- Training data covers four Lichess CC0 shards (~169k positions, 8,828 games); GM-vs-GM games are rare in these shards (3 games).
- Full-scale GPU training is prepared (`configs/phase5_train_gpu.yaml`) but was not run here (no GPU).
- WDL calibration temperature is fit on the player-disjoint validation split; see calibration section.
- Style head is the Phase 3 style model (trained on CC0 Lichess 2400+ titled games); it is not retrained in Phase 5.

## Ethics

Weights are derived solely from CC0-1.0 Lichess games and project self-play/evaluation. No personal data is bundled.
