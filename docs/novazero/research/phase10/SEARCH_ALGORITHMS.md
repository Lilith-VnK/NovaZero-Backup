# Phase 10 — Search algorithms and neural-search integration

Date: 2026-12-19.

## NovaZero native search (verified implementation)

`native/search.hpp` implements iterative-deepening principal-variation search (PVS) with
alpha-beta, transposition table, killers/history, quiescence, late-move reductions (LMR),
optional check extensions and policy ordering from the evaluator. Neural evaluation is
bucketed/incremental in `native/nnue.hpp` (HalfKP + PSQT features, WDL heads, optional
soft gate). `native/mcts.hpp` implements Gumbel/PUCT root search for hybrid experiments.
Determinism was verified in Phase 9/10 (identical best move/depth/nodes across fresh
model loads).

## Measured component contributions (Phase 9, 64 games each, 100 ms/move)

Candidate = variant vs `p9_gate` control; positive = variant stronger:

| Variant | W/D/L | score | Elo ± 95% CI | SPRT |
|---|---:|---:|---:|---|
| head_off (unconditioned shared) | 33/17/14 | .6484 | +106.3 ± 75.0 | accept_h1 |
| with_policy | 21/29/14 | .5547 | +38.2 ± 63.0 | accept_h1 |
| no_second | 13/41/10 | .5234 | +16.3 ± 51.0 | continue |
| with_check_ext | 16/30/18 | .4844 | −10.9 ± 62.0 | continue |
| no_style (clean rerun) | 15/25/24 | .4297 | −49.2 ± 66.7 | accept_h0 |
| no_lmr | 13/24/27 | .3906 | −77.2 ± 67.9 | accept_h0 |
| no_neural | 1/24/39 | .2031 | −237.5 ± 68.6 | not computed |

Conclusions: neural evaluation and LMR dominate strength; policy ordering helps; the
phase-conditioned gate hurts; the style guard hurts this model's 100 ms play.

## Evaluation-scale interaction (Phase 10 E10-1)

A previously untested confound: Phase 5 release weights are temperature-calibrated
(h32 T=1.9127, h64 T=2.0616, baked into exported weights), while Phase 7/9 candidate
exports were raw (union-val optimal T: phase7 candidate 2.4993, gate_draw05 2.5093,
shared 1.2719, gate 1.1895, phase2 1.1706, piece4 1.0156). Matched 96-game test at
6000 nodes versus Phase 5:

- raw `p9_gate_draw05`: 20-72-4, +58.5 ± 33.7 Elo.
- union-val calibrated `p9_gate_draw05` (T=2.5093): 8-68-20, **−43.7 ± 37.1 Elo**.

Softening the evaluator sharply reduced decisive wins (20 → 8) at this budget. This
contradicts the naive assumption that better validation calibration improves search;
the WDL→cp mapping and search behavior must be optimized against playing strength, not
validation CE alone. Next test: symmetric scale sweep (sharpen T<1 vs raw) with paired
matched games and identical openings/nodes, plus opponent calibration controls.

## External practice

- Stockfish: PVS/alpha-beta with TT, singular/other extensions, LMR, NULL-move pruning,
  history heuristics, and a sparse NNUE whose input accumulator updates incrementally
  (https://github.com/official-stockfish/Stockfish, nnue-pytorch README). Quiet-search
  features and pruning discipline are a large part of its strength; NovaZero currently
  lacks null-move pruning, futility pruning and advanced TT move ordering.
- Lc0: PUCT MCTS with policy+value networks and transformer research
  (https://lczero.org/blog/2024/02/transformer-progress/); requires GPU-scale training.
- Maia-2: human move prediction with skill-aware attention (arXiv:2409.20553); useful for
  style move distributions, not engine search.

## Phase 10 search roadmap

1. Finish E10-1 on the other calibrated candidates and record the negative result.
2. E10-2: evaluation-scale sweep on `p9_gate_draw05` (T=0.5/0.75/1.0) at 6000 nodes
   versus fixed Phase 5 and head-to-head; reject if no reproducible positive effect.
3. Native search parity/strength sanity after any change; add per-node throughput
   benchmark and TT hit statistics.
4. Only after data/target fixes, test classical search improvements (NMP, futility,
   aspiration windows, TT ordering) via ablations.
