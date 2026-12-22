# NovaZero Phase 11 research report

Date: 2026-12-19. Status: experimental research phase; official release remains
`release/NovaZero2_GMStyle/` (Phase 5). Decision: **no_promotion**.

## 1. Scope and starting state

Phase 11 started from the completed Phase 10 state and a verified preservation
baseline: 58 historical release/artifact files hashed, Phase 10 baseline hashes
match, and both official release weight files match `release/NovaZero2_GMStyle/manifest.json`.
The audit found 11/11 Phase 10 benchmark configs used `--style`, with the UCI
default `ObjectiveMarginCp = 40` on WDL-derived centipawns.

## 2. Phase 10 postmortem: three mechanisms, not one

### 2.1 Style-margin confound (confirmed)

`novazero/hybrid.py` only allows human-style re-ranking among root moves whose
objective score is within `ObjectiveMarginCp` of the best move. That margin is
computed on `cp_from_wdl`, so temperature scaling of logits changes the effective
width of the style band. On 120 frozen GM test positions (`configs/phase11_diagnostics.yaml`):

| Model | Val WDL CE | Mean candidates within 40 cp | Mean best-second gap |
|---|---:|---:|---:|
| Phase 5 official (calibrated) | 1.1898 | 5.17 | 25.5 cp |
| Phase 9 gate_draw05 raw | 1.1319 | 2.71 | 39.6 cp |
| Phase 10 T=0.75 | 1.2184 | 2.11 | 54.2 cp |
| Phase 10 T=0.50 | 1.4505 | 1.62 | 83.8 cp |
| Phase 10 T=4.00 | 1.0657 | 20.38 | 8.9 cp |

Thus the same 40 cp setting spans a 12.6x range of candidate width across models.
T=4.0 has the best validation CE and the widest style band; T=0.5 has the
narrowest band and poor validation CE. Phase 10's temperature comparisons were
therefore comparing different style-selection policies.

### 2.2 Objective-only vs style-enabled evidence (E11-1)

All Phase 11 matches are 96 games, colour-swapped paired openings, zero forfeits
and zero timing overruns:

| Arm | Budget | Style | W-D-L | Elo vs Phase 5 | 95% CI |
|---|---|---|---:|---:|---|
| T=0.5 | 6000 nodes | on (Phase 10) | 28-64-4 | +88.7 | ±38.6 |
| T=0.5 | 6000 nodes | off (Phase 11) | 20-64-12 | +29.0 | ±40.0 |
| T=0.75 | 6000 nodes | on (Phase 10) | 36-48-12 | +88.7 | ±49.0 |
| T=0.75 | 6000 nodes | off (Phase 11) | 28-56-12 | +58.5 | ±44.6 |
| T=0.5 | 12000 nodes | on (Phase 10) | 16-64-16 | +10.9 | ±34.0 |
| T=0.5 | 12000 nodes | off (Phase 11) | 8-60-28 | -73.5 | ±41.8 |
| T=0.75 | 12000 nodes | on (Phase 10) | 24-56-16 | +29.0 | ±40.0 |
| T=0.75 | 12000 nodes | off (Phase 11) | 20-56-20 | 0.0 | ±44.9 |
| T=0.5 | 100 ms | on (Phase 10) | 16-64-16 | -58.5 | ±53.3 |
| T=0.5 | 100 ms | off (Phase 11) | 27-32-37 | -36.3 | ±56.9 |
| T=0.75 | 100 ms | on (Phase 10) | 20-56-20 | -10.9 | ±53.6 |
| T=0.75 | 100 ms | off (Phase 11) | 22-44-30 | -29.0 | ±51.2 |

Removing style changes both level and budget trend. Objective-only T=0.5 is
positive at 6000 nodes (+29.0) but clearly negative at 12000 nodes (-73.5), while
style-on hides that regression and gives +10.9. At 100 ms both objective-only
arms are negative (-36.3 and -29.0; style-on was -58.5 and -10.9), so no
temperature arm is positive at both 12000 nodes and 100 ms. The style band is a
real confound, but is not the only mechanism: raw/sharp WDL scale also degrades
search at higher depth, and timing/search diagnostics show why time budgets differ.

Bidirectional margin controls at 6000 nodes confirm candidate width as the
mechanism in the style-on direction: narrowing T=4.0 from 40 cp to 15 cp (width
20.38 -> 5.02, close to Phase 5's 5.17) shifted the result from -43.7 ± 42.3 to
+29.0 ± 40.0 (20-64-12), while widening T=0.5 from 40 cp to 160 cp (width
1.62 -> 5.92) shifted +88.7 ± 38.6 to +14.5 ± 47.0 (24-52-20). Both shifts move
toward the common-width range, but these are 6000-node screens without
two-budget confirmation.

### 2.3 Search-scale and timing evidence (E11-0)

`novazero/phase11_diagnostics.py` ran 30 frozen positions per model at three
budgets (no style):

| Model | 6000 nodes | 12000 nodes | 100 ms |
|---|---:|---:|---:|
| Phase 5 (H32) | d=3.03, 1.45M nps, 6.1k nodes | d=3.47 | d=6.00, 148k nodes, 100.1 ms |
| T=0.5 (H64) | d=2.70, 1.13M nps, score std 188 cp | d=3.30, 12k nodes | d=6.13, 109.5k nodes, 100.1 ms |
| T=4.0 (H64) | d=2.70, 1.16M nps, score std 22 cp | d=3.30 | d=6.33, 110.3k nodes, 100.1 ms |

Phase 5 searches about 30% faster than the H64 candidates and reaches slightly
deeper search at the same 100 ms budget. The 100 ms budget searches ~18x more
nodes than the 6000-node budget, reaching depth ~6 versus depth ~3. Best-move
agreement between 6000 nodes and 100 ms is only 0.17-0.30 across models, so node
and time budgets are not interchangeable evaluations. Sharp T=0.5 produces score
standard deviation 188-213 cp versus 45.5-77.5 cp for Phase 5, an evaluation
overconfidence signature that interacts with search stability and style margins.

## 3. Calibration vs playing strength (E11-0)

Improved WDL calibration does not automatically improve matches. T=4.0 has the
lowest val CE (1.0657) and gm_v3 CE (1.1052), yet with the default 40 cp margin it
suffered aggressive style re-ranking (20.38 candidates). The diagnostic separates
three objectives: statistical WDL quality, style-band selectivity, and search
compatibility. A candidate must report all three; none may be inferred from another.

## 4. Architecture and search implications

The current sparse half-king NNUE-style encoder remains the best CPU inference
foundation: it matches the low-sparsity, low-latency principles documented by
Stockfish NNUE, and our measured H32 vs H64 speed gap has a direct fixed-time cost.
Transformer/attention and large residual networks remain research candidates, but
they currently fail the 1M-evaluations/s CPU constraint and would require batch/GPU
serving or distillation into a sparse student. See `ARCHITECTURE_COMPARISON.md`
and `SEARCH_RESEARCH.md`.

## 5. Dataset work (E11-2)

The frozen `union_v3` train split has 407,451 rows from 7,372 games, median 51
rows/game, 0 duplicate FEN rows, and balanced domains (168,737 / 238,714) and
sides (203,227 / 204,224). A derived game-capped split (`max 32` evenly spaced
positions per game) retains all 7,372 games in 215,789 rows (52.96%), median 32
rows/game, 0 duplicate FEN rows, and 0 train/val game-hash overlap. Training the
shared draw-weighted recipe on this split completed 318 steps in 39 s (val CE
1.1548 vs 1.1317 for the full split), showing that dropping 47% of positions
loses some validation fit. At 6000 nodes (96 games each, zero forfeits/overruns)
the game-capped candidate scored +43.7 ± 37.1 style-on (20-68-8) and +29.0 ± 44.8
objective-only (24-56-16) against Phase 5; it did not beat full-data
shared_draw05 (+58.5 style-on in Phase 10) and has no 12000-node or 100 ms
confirmation. See `DATASET_RESEARCH.md`.

## 6. GM-identity evaluation (E11-4)

The new framework evaluates frozen GM test sets separately from Elo. On
`gm_v3_test` (7,774 positions) policy top-1 agreement is 0.1648 for Phase 5,
0.1638 for gate_draw05 and T=4.0, and 0.1374 for the game-capped candidate;
policy CE is 2.986-3.045. On a 32-position frozen sample with a fixed depth-10
Stockfish oracle, human-top moves average 9.3 cp loss (0% >100 cp), while the
objective policy-head argmax averages 414.8 cp (Phase 5) to 782.4 cp (cap32).
The policy head is a move-distribution model, not a verified best-move selector:
this is a decisive negative result against using top-1 policy imitation as a
playing-strength metric. See `GM_INTELLIGENCE_RESEARCH.md`.

## 7. Conclusions and open work

- No candidate satisfies the two-budget positive-CI promotion criterion; official
  Phase 5 remains unchanged.
- The strongest confirmed mechanisms are (1) style-margin scale confounding,
  (2) evaluation sharpness/search-budget interaction, and (3) H32/H64 inference
  speed and calibration tradeoffs.
- GPU-scale training, broad legal GM data acquisition, and larger confirmation
  runs remain open engineering work; nothing in this report claims those ran.
