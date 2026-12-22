# Phase 10 — Hybrid architecture and neural-search integration

Date: 2026-12-19. Evidence: `artifacts/phase9/benchmarks/`,
`artifacts/phase9/results_summary.json`, `artifacts/phase10/calibration.json`,
`artifacts/phase10/benchmarks/`, `native/nnue.hpp`, `native/search.hpp`.

## Components currently in NovaZero

- Classical engine + NNUE-style incremental evaluator (C++17/AVX2, `native/`), 41,600
  binary features, H=64/H2=64 MLP, exported as NPZ and loaded by `novazero/native.py`.
- Policy head used for move ordering; secondary NNUE (`nnue_secondary.npz`) blended
  where configured; optional WDL experts (shared, phase2, piece4, gated) with
  Python/native routing on material cut points (22/44/62).
- Search: PVS/alpha-beta with transposition table, LMR, check extensions, and a
  Gumbel/PUCT root search API; UCI interface with deterministic fixed-depth search.
- Style head guarded by a centipawn margin on top of the search best move.

## Controlled evidence from Phase 9 ablations (96 games each, 100 ms/move, vs gate)

| Variant | Score line (W-D-L vs gate) | Elo variant vs gate |
|---|---|---|
| head_off (shared/experts disabled) | 33-17-14 | +106.3 +/- 75.0 |
| no_neural | 1-24-39 | -237.5 +/- 68.6 |
| no_lmr | 13-24-27 | -77.2 +/- 67.9 |
| no_second | 13-41-10 | +16.3 +/- 51.0 |
| no_style | 17-36-11 / rerun 15-25-24 | +32.7 +/- 56.2 / -49.2 +/- 66.7 |
| with_check_ext | 16-30-18 | -10.9 +/- 62.0 |
| with_policy | 21-29-14 | +38.2 +/- 63.0 |

Interpretation with the confidence intervals respected: neural evaluation is clearly
valuable (~240 Elo vs no-neural), LMR is positive (~77 Elo), and expert-head
conditioning is negative at 100 ms (the unconditioned control beat gate by >100 Elo).
Secondary-model blending, style, policy ordering and check extensions are within
noise at 96 games and need larger samples before any claim.

## Evaluation-scale coupling (Phase 10 finding)

Phase 9 candidate exports were raw/uncalibrated while Phase 5 release weights carry
calibration baked in, confounding candidate-vs-Phase-5 strength with WDL scale.
Phase 10 E10-1 scaled candidates by T fit on union_v3 val and re-ran matched 6000-node
matches (96 games, same openings, secondary model, style head):

| Candidate (T) | 6000-node Elo vs Phase 5 | W-D-L |
|---|---:|---|
| gate_draw05 raw (T=1) | +58.5 +/- 33.7 (Phase 9) | 20-72-4 |
| gate_draw05 calibrated (T=2.5093) | -43.7 +/- 37.1 | 8-68-20 |
| phase7_candidate raw (T=1) | +32.7 +/- 41.8 (Phase 9) | 16-64-16 |
| phase7_candidate calibrated (T=2.4993) | -0.0 +/- 40.1 | 16-64-16 |
| p9_shared raw (T=1) | -58.5 +/- 39.5 (Phase 9) | 8-64-24 |
| p9_shared calibrated (T=1.2719) | -73.5 +/- 41.8 | 8-60-28 |

Calibration improves GM-domain CE/ECE but lowers score at 6000 nodes in every
controlled pair. So "better calibrated" is not "stronger in search": the engine's
WDL->CP conversion and search use the sharpness of the raw logits.

### E10-2: temperature dose-response at 6000 nodes (96 matches each, same openings)

| WDL temperature (gate_draw05) | Score vs Phase 5 | Elo ± 95% CI |
|---|---|---:|
| T=0.5 | 28-64-4 | +88.7 ± 38.6 |
| T=0.75 | 36-48-12 | +88.7 ± 49.0 |
| T=1.0 raw (Phase 9) | 20-72-4 | +58.5 ± 33.7 |
| T=2.5093 (val-fit) | 8-68-20 | −43.7 ± 37.1 |
| T=4.0 | 12-60-24 | −43.7 ± 42.3 |

The direction is consistent (sharper is better at 6000 nodes, softening hurts), but the
6000-node screen is not monotonic in a strict statistical sense: T=0.5 and T=0.75 tie in
mean and their CIs overlap T=1.0. This is screening only.

### E10-3: shared vs gate × draw-weight factorial (6000 nodes)

| Architecture | Draw weights | Score vs Phase 5 | Elo ± 95% CI |
|---|---|---:|---:|
| shared | no (Phase 9 `p9_shared`) | 8-64-24 | −58.5 ± 39.5 |
| gated (Phase 9 `p9_gate_draw05`) | yes | 20-72-4 | +58.5 ± 33.7 |
| shared (`shared_draw05`, trained 600 steps, 68.5 s) | yes | 28-56-12 | +58.5 ± 44.6 |

Draw weighting, not expert gating, is the factor that moves 6000-node score: the shared
model with draw weights reaches the same mean as the gated model without the gate's
architecture.

### E10-4: pre-registered confirmation of T=0.5 and T=0.75 (96 matches per cell)

| Arm | Budget | Score vs Phase 5 | Elo ± 95% CI | CI lower |
|---|---|---:|---:|---:|
| T=0.5 | 12000 nodes/move | 13-73-10 | +10.9 ± 34.0 | −23.1 |
| T=0.5 | 100 ms/move | 20-40-36 | −58.5 ± 53.3 | −111.8 |
| T=0.75 | 12000 nodes/move | 20-64-12 | +29.0 ± 40.0 | −11.0 |
| T=0.75 | 100 ms/move | 27-39-30 | −10.9 ± 53.6 | −64.5 |

Zero overruns and zero forfeits in every cell; all 12 openings identical to the
screening runs. The 6000-node advantage does not confirm at either higher budget: mean
Elo shrinks at 12000 nodes and turns negative at 100 ms, and every 95% CI lower bound is
below zero. Combined with the Phase 9 `gate_draw05` 100 ms result (−62.2 ± 54.8), the
WDL-scale effect is a low-budget phenomenon, not a confirmed strength gain.

## Integration lessons and next design targets

1. **One tunable scale, exposed and measured.** Treat WDL temperature as an engine
   hyperparameter (e.g. `eval_scale`) fitted on playing strength, not solely on
   validation CE/ECE; report it with every export and model card.
2. **Separate probability calibration from search scale.** Keep exported WDL/CP
   conversion explicit (raw logits + calibrated probabilities + search scale) so
   ablations do not silently change the evaluation.
3. **Prefer shared MLP + policy ordering on current CPU/data budget.** Expert/gated
   conditioning did not beat the shared control; only re-test with materially more
   data/load per expert.
4. **Neural evaluation remains the dominant strength component**; next measurable
   gains should target search-eval quality (deeper selective search, TT/LMR tuning,
   endgame handling) and evaluation consistency across depths (see
   `NEURAL_ARCHITECTURES.md`) rather than adding heads.
