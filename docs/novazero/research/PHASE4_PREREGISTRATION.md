# Phase 4 — Pre-registration (written and frozen before opening the sealed set)

Date: 2026-12-17 (UTC). This document and `configs/phase4_prereg.yaml` are frozen before
`python -m novazero.sealed open` is run. The sealed evaluation script verifies the sealed
dataset SHA-256 and this document's SHA-256, writes a one-shot marker
(`artifacts/phase4/sealed_open.json`), and refuses a second open.

## Sealed test set

- File: `artifacts/phase4/sealed/sealed_test.npz`
- SHA-256: `e158c866f3956879df9ca7cc5df7d80b4abe7692a558ea11b8d1998521efda6f`
- Source: `Lichess/standard-chess-games` (Hugging Face, CC0-1.0), month 2024-02, shard
  `train-00000-of-00388.parquet` (170,324,630 bytes, SHA-256
  `7b272ea248053d081cf981bf574ac1157c019f74dfeb72d53ec84497d64e21c3`).
- Filter: both players >= 2400 Elo, at least one titled player, no bots, max 120 plies,
  160 games sampled with seed 2027; 4,000 positions sampled with seed 2027
  (158 games, type histogram: opening 1074, middlegame_quiet 1562,
  middlegame_tactical 796, endgame_quiet 484, endgame_tactical 84).
- Provenance: a different month shard than the Phase 3 Lichess 2024-01 shards and the
  Phase 2 ChessFENS smoke rows. No sealed game was used for training, model selection,
  threshold calibration or tuning. Thresholds below were derived only from the public
  Phase 3 held-out test split (`artifacts/phase4/human_eval.json`, run before this
  document; style top-1 0.199, top-3 0.404, uniform top-1 0.054, type accuracy 0.699,
  macro-F1 0.580, hybrid margin violations 0/120, self-harm 0/120, hybrid mean loss
  2.7 cp vs objective baseline 7.7 cp).
- Overlap note: `FEN`-level overlaps with the Phase 3 dataset are book/opening
  positions that occur in any human game collection; game IDs and months are disjoint.

## Models evaluated (frozen checkpoints)

- Primary NNUE: `artifacts/rl_smoke/promoted/model_export.npz`
- Secondary NNUE: `artifacts/smoke/model_export.npz`
- Style head: `artifacts/phase3/style/style_net.npz`
- Hybrid engine configuration: search depth 3, verifier depth 4, objective margin 40 cp,
  style weight 1.0, risk aversion 0.5, refine root moves 16, self-harm threshold 150 cp.

## Pre-registered acceptance thresholds (all must pass)

Human-likeness on the sealed set (`python -m novazero.human_eval` with 3000 agreement
positions and 120 hybrid-analysis positions, evaluation seed 2029):

| Metric | Threshold |
|---|---|
| Style head GM top-1 agreement (overall) | >= 0.150 |
| Style head GM top-3 agreement (overall) | >= 0.320 |
| Style top-1 / uniform top-1 ratio | >= 2.5 |
| Style top-3 / uniform top-3 ratio | >= 2.0 |
| Style top-1 minus objective-policy top-1 | >= 0.000 |
| Style top-1 agreement, opening phase | >= 0.250 |
| Style top-1 agreement, middlegame phase | >= 0.080 |
| Style top-1 agreement, endgame phase | >= 0.100 |
| Position-type head accuracy | >= 0.600 |
| Position-type head macro-F1 | >= 0.450 |
| Hybrid margin-violation rate (loss > 40 cp vs verifier) | <= 0.020 |
| Hybrid self-harm rate (loss > 150 cp vs verifier) | <= 0.020 |
| Hybrid mean objective loss minus objective baseline mean loss | <= 0.000 |
| Hybrid GM hit-at-1 | >= 0.040 |
| Hybrid style top-3 rate | >= 0.150 |
| Hybrid style deviation rate (move differs from objective best) | >= 0.500 |

## External gauntlet acceptance (separate, not part of the sealed set)

Config: `configs/phase4_gauntlet.yaml`. Release build `release/NovaZero1_GMStyle/`
plays 24 colour-swapped-opening games per opponent at fixed 50 ms/move against
Stockfish 19 `UCI_LimitStrength` Elo 1320 and Skill Level 0; trinomial SPRT with
elo0 -50, elo1 +50, alpha = beta = 0.05 (upper 2.944, lower -2.944), max 120 plies per
game.

| Check | Threshold |
|---|---|
| Illegal moves / forfeits / startup errors by NovaZero | 0 |
| NovaZero timing overruns (> 1.5 x budget + 20 ms) | <= 2% of moves |
| SPRT outcome | reaches a bound or max_games, reported with LLR |
| Elo estimate with 95% CI | reported per opponent |

The gauntlet is a strength *measurement* with honest reporting; a negative Elo estimate
against Stockfish is a valid result and is not hidden or re-tuned after the sealed open.

## Release acceptance

- `release/NovaZero1_GMStyle/NovaZero1_GMStyle` answers `uci` with
  `id name NovaZero1_GMStyle`, returns a legal `bestmove` to `go movetime 50`, and its
  manifest hashes verify.
- Model card, checkpoint hashes, license audit and reproducibility manifest are present
  in the release.
