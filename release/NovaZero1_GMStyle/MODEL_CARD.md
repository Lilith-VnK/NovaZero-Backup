# NovaZero1_GMStyle — Model Card

Version 1.0.0 · created 2026-12-17T19:48:09+00:00

## Engine

Hybrid: C++17 native NNUE-policy/value engine with PVS + transposition table + quiescence, Gumbel/PUCT self-play support, root uncertainty/ensemble verification, and a Python UCI layer applying a style/per-position-type decision head within a verified objective margin (40 cp default).

- Default objective margin: 40 cp
- Time management: UCI movetime or clock/increment budget split 45% main / 20% verification / overhead

## Models and checkpoint hashes

### nnue_primary

- Path: `artifacts/rl_smoke/promoted/model_export.npz`
- SHA-256: `3e24926285f3053346de9a02fed3def862744b778c7a171a76898b281b24f8c2`
- Architecture: HalfKP-style 40961-feature embedding, H=128, H2=64 hidden, 3 WDL + 1858 policy outputs (incremental AVX2 native evaluator)
- Training data: Phase 1/2: Maxlegrec/ChessFENS smoke rows (20k) + Phase 2 RL self-play replay

### nnue_secondary

- Path: `artifacts/smoke/model_export.npz`
- SHA-256: `76ccb89b7c24faeda0e7eda1af4ecb90a9bdcd27e7167612a469757557946e20`
- Architecture: Same NNUE architecture as primary; used for ensemble disagreement/verification
- Training data: Phase 1: Maxlegrec/ChessFENS smoke rows (20k)

### style_head

- Path: `artifacts/phase3/style/style_net.npz`
- SHA-256: `f48876852cb538387ae73d455cf8dee632491b52e7b40348854203bd73c25140`
- Architecture: Numpy style/condition network: 32 position features -> H=128 MLP -> 1858 human-move policy + 5 position-type classes
- Training data: Phase 3: Lichess/standard-chess-games 2024-01 shards 0-2, CC0-1.0, 2400+ titled games (2,875 games / 184,131 positions), game-level split

## Evaluation results

Metric that counts: Human-likeness: GM move top-1/top-3 agreement by phase against held-out GM moves, style-head position-type accuracy/macro-F1, hybrid margin-violation and self-harm rate vs deeper verifier, style deviation/top-3 consistency; strength: external Stockfish gauntlet Elo with SPRT LLR.

Baselines: Uniform-over-legal for move agreement; objective NNUE policy head for move agreement and objective search best move for self-harm; constant prior and uniform policy for Phase 1 evaluator.

### Sealed test set (opened once)

- Passed pre-registered thresholds: **True**
- Opened: 2026-12-17T19:31:22+00:00; sealed SHA-256 `e158c866f3956879df9ca7cc5df7d80b4abe7692a558ea11b8d1998521efda6f`

| Metric | Value |
|---|---|
| Style GM top-1 agreement (n=3000) | 0.1990 |
| Style GM top-3 agreement | 0.4017 |
| Uniform baseline top-1 / top-3 | 0.0566 / 0.1511 |
| Objective policy GM top-1 / top-3 | 0.1493 / 0.3380 |
| Style top-1 opening / middlegame / endgame | 0.3532 / 0.1245 / 0.2143 |
| Type-head accuracy / macro-F1 | 0.7137 / 0.6211 |
| Hybrid margin-violation rate | 0.0000 |
| Hybrid self-harm rate (>150 cp) | 0.0000 |
| Hybrid vs objective mean loss (cp) | 1.88 vs 7.34 |
| Hybrid style top-3 rate / deviation rate | 0.2667 / 0.9333 |

### External gauntlet (Stockfish 19, fixed 50 ms/move, colour-swapped openings)

SPRT: elo0=-50.0, elo1=50.0, alpha=0.05, beta=0.05 (bounds -2.9444389791664403..2.9444389791664403)

| Opponent | Games | W/D/L | Score | Elo est. ± 95% CI | LLR | SPRT | Forfeits | Timing overruns |
|---|---|---|---|---|---|---|---|---|
| stockfish_elo1320 | 12 | 0/0/12 | 0.000 | -2400.0 (CI undefined) | -3.454 | accept_h0 | 0 | 0 |
| stockfish_skill0 | 12 | 0/3/9 | 0.125 | -338.0 ± 194.6 | -3.473 | accept_h0 | 0 | 0 |

## Intended use

- Research and education on hybrid neural chess engines and human-like move modelling.
- Local analysis, engine-vs-engine testing, and reproducibility of NovaZero phases 1-4.

## Out of scope

- Online rated play or any use that violates a platform's engine-assistance rules.
- Claims of superhuman strength: weights are smoke-scale and gauntlet results are modest/negative vs Stockfish.
- Commercial redistribution while the ChessFENS-derived NNUE weights carry an undeclared license.

## Limitations

- NNUE weights were trained on a 20k-row smoke split on CPU, not full-scale self-play; playing strength is low.
- Style head was trained on a 184k-position subset; per-phase agreement is much stronger in openings than middlegames.
- Timing overhead was controlled by persistent transposition table and 45%/20% budget split; very short movetimes (<20 ms) may still overshoot.
- Sealed test set is drawn from Lichess 2400+ titled games; results do not establish strength against other populations.

## Ethics

Released as an open research artifact for local evaluation. Do not use to cheat in online or over-the-board events. Flagged data-license risk must be resolved before public redistribution.
