# Phase 10 — Human Grandmaster playing intelligence

Date: 2026-12-19. Evidence: `artifacts/phase9/style_continuation.json`,
`novazero/style.py`, `novazero/phase7_style.py`, `novazero/phase9_style.py`,
`docs/novazero/research/phase9/PHASE9_REPORT.md`.

## Objective and separation of metrics

Objective A (playing strength) and Objective B (Grandmaster playing identity) are
evaluated separately. A style system is only useful if it (1) never lowers tactical
correctness below the search baseline beyond a bounded margin and (2) produces a
statistically measurable, position-adaptive distinction from generic engine choices
on unseen players/data. Neither condition is currently demonstrated.

## What exists

- A learned style head trained on GM broadcast data (player/identity labels and
  move targets) is loaded through UCI (`--style .../style_head.npz`).
- A soundness guard restricts the style choice to moves within a configurable
  centipawn margin of the search best move (`release .../style head` config); the
  Phase 9 "use style" fix made the guard effective.

## Measured Phase 9 results (n=9,027 GM test positions, 87 distinct identities)

| Metric | Value |
|---|---:|
| Style policy top-1 / top-3 / top-5 | 0.1455 / 0.3136 / 0.4283 |
| Style move-type accuracy | 0.6965 |
| Identity signal across 82 identities (dispersion index / z) | 1.066 / 0.42 (not significant) |
| Style top-1 mean cp loss vs reference | 57.85 cp (95% CI 51.13-64.71), median 45 |
| Style top-1 inaccuracy (>50 cp) / blunder (>200 cp) | 45.6% / 2.4% |
| Style choice accepted by guard (<= 40 cp margin) | 47.2%; disabled 52.8% |
| Guarded engine mean cp loss | 7.34 cp (95% CI 5.89-8.88) |
| GM-played move mean cp loss | 39.24 cp (95% CI 34.03-44.91) |

## Root cause of the Phase 9 style findings

1. The unguarded style head predicts human moves from position features only; human
   moves are distributed broadly and include mistakes, so argmax style moves lose
   ~58 cp on average—consistent with the GM reference average (~39 cp) plus
   prediction noise. Applying it without a guard is unsound by construction.
2. The guard works as intended for tactical safety (mean loss drops to 7.34 cp), but
   it changes only a minority of moves (the Phase 9 engine audit reported 9/24 moves
   changed after the UseStyle fix; earlier "0/24" was the pre-fix configuration).
3. Identity conditioning did not generalize: the identity dispersion test across
   held-out players has z=0.42, i.e. the style head does not produce measurably
   distinct per-player behavior. Treating a style head's existence as identity is
   not supported by data.
4. The Phase 9 style ablation was statistically inconclusive: `no_style` gave +32.7
   +/- 56.2 Elo and the rerun -49.2 +/- 66.7 Elo vs gate (96 games each).

## Design principles for a valid Phase 10+ identity system

- **Soundness first.** Restrict style to moves within the search-best margin; never
  override forced tactics, forced defense, checks against mate, or clear winning
  lines. Separate tactical safety constraints from strategic preference weights.
- **Adaptive character.** Style should activate when the position has multiple
  objectively reasonable moves (e.g. within 20-40 cp) and the position is not
  forced; weight strategic features (initiative, pawn structure, king safety,
  piece activity, prophylaxis) rather than fixed move templates.
- **Learn from GM-vs-GM data only**, with verified player identity and dated title
  records; cluster players by measured preferences, not by names, and require
  leave-one-player-out validation.
- **Measure identity separately.** For each held-out player/cluster report:
  top-k move agreement with that player's actual moves versus a neutral/GM-average
  baseline, KL divergence between style move distributions, fraction of style
  choices outside the sound set, and a classifier test (can an identity classifier
  distinguish clusters on held-out positions?).
- **Never optimize strength against the style metric** and never optimize style
  against the frozen test set; use a separate validation split of games/players.

## Status

Not achieved in Phase 9 or Phase 10. Existing numbers are baseline evidence, not a
Grandmaster identity claim. Next implementable step: a leave-one-player-out
style-preference model with margin-gated selection and the decision-level metrics
above, trained on `gm_broadcast_v4` (3,446 train / 156 val / 117 test games split by
game) after adding identity/player metadata to the position extraction pipeline.
