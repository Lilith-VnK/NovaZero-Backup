# Phase 11 search and neural integration research

## What the current search does

`native/search.hpp` implements iterative-deepening PVS alpha-beta with a
transposition table, quiescence search, killers/history, null-window searches,
late-move reductions and optional root-move refinement. The hybrid engine
(`novazero/hybrid.py`, `novazero/uci.py`) runs native search, optionally evaluates
a secondary model for uncertainty, and re-ranks moves within a style margin.

Search diagnostics (`novazero/phase11_diagnostics.py`, 30 frozen positions,
no style, documented in `artifacts/phase11/diagnostics.json`) measured:

| Model | 6000 nodes | 12000 nodes | 100 ms |
|---|---:|---:|---:|
| Phase 5 H32 | depth 3.03, 4.5 ms, 1.45M nps | depth 3.47, 8.4 ms | depth 6.00, 147.8k nodes, 100.1 ms |
| gate_draw05 H64 | depth 2.67, 5.9 ms, 1.10M nps | depth 3.27, 11.1 ms | depth 6.07, 105.6k nodes, 100.1 ms |
| T=0.5 H64 | depth 2.70, score std 187.9 cp | depth 3.30, score std 213.0 cp | depth 6.13, 109.5k nodes, score std 118.3 cp |
| T=4.0 H64 | depth 2.70, score std 21.7 cp | depth 3.30, score std 24.9 cp | depth 6.33, 110.3k nodes, score std 87.4 cp |

Best-move agreement across budgets was low: 0.77 for Phase 5 between 6000 and
12000 nodes, but only 0.30 between 6000 nodes and 100 ms; T=0.5 had 0.70 and 0.13.
A 100 ms search is therefore not an incremental extension of a 6000-node search:
it reaches roughly twice the depth with 18x the nodes.

## Findings

### 1. Fixed-node and fixed-time results are different experiments

At 96 games per arm, objective-only T=0.5 scored +29.0 ± 40.0 at 6000 nodes,
-73.5 ± 41.8 at 12000 nodes and -36.3 ± 56.9 at 100 ms; objective-only T=0.75
scored +58.5 ± 44.6, 0.0 ± 44.9 and -29.0 ± 51.2 at the same budgets.
Style-enabled Phase 10 scored +88.7 ± 38.6, +10.9 ± 34.0 and -58.5 ± 53.3 for
T=0.5, and +88.7 ± 49.0, +29.0 ± 40.0 and -10.9 ± 53.6 for T=0.75. No arm is
positive at both 12000 nodes and 100 ms. Because Phase 5 is ~30% faster per node,
a fixed-time match also changes effective depth/node count, not just evaluation.

### 2. Style margin is a search parameter

`ObjectiveMarginCp=40` is compared against `cp_from_wdl` scores. The diagnostic
showed mean root candidates within 40 cp ranging from 1.62 (T=0.5) to 20.38
(T=4.0), while Phase 5 has 5.17. In `native/search.hpp` root refinement re-searches
up to 16 root moves within `margin+1`; at fixed time this refinement competes with
the main PVS budget. Candidate width therefore couples style, evaluation scale and
time management. Bidirectional margin controls at 6000 nodes (96 games each):
T=4.0 narrowed to 15 cp scored +29.0 ± 40.0 (20-64-12) versus -43.7 ± 42.3 at
the default 40 cp, and T=0.5 widened to 160 cp scored +14.5 ± 47.0 (24-52-20)
versus +88.7 ± 38.6 at 40 cp. Both controls shift in the predicted direction.

### 3. Evaluation sharpness changes search behavior

T=0.5 raises the standard deviation of root scores from 21.7-24.9 cp (T=4.0) to
187.9-213.0 cp at fixed nodes. A nonlinear score transform is not invariant in a
practical PVS search with integer bounds, LMR, TT entries and a fixed cp style
margin: it changes ties, candidate bands, reductions and search instability even
if a perfect minimax tree would make many of those choices equivalent. T=4.0
also has the lowest WDL CE, yet its wide style band and lower H64 throughput make
it lose at default settings; this is a concrete example of why calibration alone
is not a strength proof.

### 4. Policy outputs and objective evaluation must be separated

Root policy ordering is a move-ordering aid, not proof of move quality. The
GM-identity evaluation found policy-top-1 Stockfish regret of 414.8 cp (Phase 5)
to 782.4 cp (cap32), versus 9.3 cp for human-top moves on 32 frozen positions.
Policy pruning/ordering should only be enabled behind a controlled node-budget
test, and never substituted for objective verification.

## Experiment and engineering recommendations

1. Run every serious candidate at 3 budgets: 6000 nodes, 12000 nodes, 100 ms,
   with style-off and style-on recorded separately.
2. Add explicit instrumentation for root candidate count, depth reached after
   root refinement, refinement time fraction, TT cutoffs and PVS fail-high/low
   counts. Current `root_scores` output includes unrefined/unsearched entries and
   should not be used as a candidate-width metric without filtering.
3. Make style margin a function of a declared evaluation calibration (or expose a
   separate calibration/margin mode) before using style gains as strength gains.
4. Profile and optimize H64 inference before expanding gated experts; current H64
   loses ~25-30% node throughput versus H32 at fixed time.
5. Consider continuation-history/killer improvements and TT independent of neural
   scale, then test with paired openings at 96+ games; do not add search complexity
   without two-budget evidence.

## References

- Stockfish NNUE low-latency CPU design: https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html
- Maia-2 notes search degrades pure human move prediction; this supports keeping
  human-style metrics separate from search strength (https://arxiv.org/abs/2409.20553).
