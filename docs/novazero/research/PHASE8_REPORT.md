# Phase 8 — Consistent strength validation & component-level optimization

All numbers below come from runs recorded under `artifacts/phase8/` (this phase) and
the preserved Phase 5/6/7 artifacts. Configs: `configs/phase8_*.yaml`. Nothing was
promoted; `release/NovaZero2_GMStyle/` (Phase 5) remains the official release.

## 1. Baseline preservation

Phase 5 release, Phase 6/7 checkpoints, datasets, configs, logs, benchmark results and
both promotion decisions are intact (verified by `novazero/phase8_summary.py` section
`preserved`: all true). No historical artifact was deleted.

## 2. Resolving the 100 ms/move benchmark

The Phase 7 100 ms result (96 games, +7.2 ± 52.1, SPRT continue) was extended with 160
additional matched games using the identical opponent, opening pool (12 openings × 8
games), time control and hardware protocol (`configs/phase8_movetime100_continuation.yaml`):

| sample | games | W / D / L | score | Elo vs Phase 5 | SPRT (±50 bounds) |
|---|---|---|---|---|---|
| Phase 7 original | 96 | 28 / 42 / 26 | 0.5104 | +7.2 ± 52.1 | continue |
| Phase 8 continuation | 160 | 46 / 67 / 47 | 0.4969 | −2.2 ± 41.0 | continue (LLR −0.50) |
| **Combined** | **256** | **74 / 109 / 73** | **0.5020** | **+1.4 (CI ≈ [−41, +44])** | **continue (LLR 0.51)** |

Answer: **no, the Phase 7 edge does not generalize to longer budgets.** With 256 games
the difference from Phase 5 is +1.4 Elo with a confidence interval spanning zero, and the
SPRT remains in `continue` even at generous ±50 Elo bounds. Integrity: 0 forfeits, 0
overruns (mean 66.9 ms, max 122.0 ms per move).

## 3. Component-level ablation

Six 64-game matched ablations at 100 ms/move against the Phase 5 release, all with the
same openings and protocol (new UCI options `UseLmr`, `CheckExtension`; `--opt` flag in
`novazero/uci.py`; configs `configs/phase8_ablation_*.yaml`):

| ablation | W / D / L | score | Elo vs Phase 5 (± 95% CI) |
|---|---|---|---|
| full Phase 7 candidate (reference, from §2) | — | — | +1.4 |
| no_style (style head + margin band off) | 14 / 31 / 19 | 0.4609 | −27.2 ± 61.1 |
| no_policy (policy ordering off) | 23 / 23 / 18 | 0.5391 | +27.2 ± 68.2 |
| **no_neural (classical eval only)** | **0 / 17 / 47** | **0.1328** | **−325.9 ± 81.6** |
| no_second (ensemble second model off) | 14 / 32 / 18 | 0.4688 | −21.7 ± 60.2 |
| no_lmr (LMR off) | 14 / 29 / 21 | 0.4453 | −38.2 ± 63.0 |
| with_check_ext (check extensions on) | 21 / 21 / 22 | 0.4922 | −5.4 ± 69.8 |

Reading (with the caveat that 64-game CIs are wide, so differences below ~60 Elo are
indicative only):

- The **neural WDL evaluator is the dominant strength contributor** (~326 Elo); without
  it the engine loses to the Phase 5 classical-hybrid at every ablation budget.
- Removing the style head, the second ensemble model, or LMR each costs roughly 20–40 Elo
  relative to the candidate's own level (each CI comfortably includes 0).
- **Policy ordering is neutral-to-slightly-negative** at this budget (+27 ± 68 relative to
  candidate); keeping it is a tie-break, not proven value.
- Check extensions on top of the current defaults are neutral (−5 ± 70).
- Attribution: the Phase 7 candidate's small strength gain over Phase 5 comes from the
  neural evaluation + search interaction, not from the style layer; no single search
  component shows a replicable standalone gain at this sample size.

## 4. Neural-evaluation investigation (`novazero/phase8_neural.py`, `configs/phase8_neural.yaml`)

Calibrated WDL top-1 on frozen eval sets (temperature fitted on validation only):

| model | eval60 | v4_test | gm_v3_test |
|---|---|---|---|
| Phase 5 release (H32) | **0.567** | 0.534 | 0.294 |
| Phase 7 candidate (H64, draw05) | 0.500 | **0.547** | **0.338** |

- Game-phase breakdown (`artifacts/phase8/neural_investigation.json`): the candidate's
  deficit to Phase 5 is concentrated in eval60's tagged opening/middlegame slices while it
  leads on the v4/gm_v3 test sets — the two training distributions disagree, and each
  model wins on the distribution closer to its own training data.
- Calibration: ECE15 ≤ 0.088 everywhere; both engines are well calibrated, so calibration
  is not the strength bottleneck.
- WDL-accuracy vs playing strength: Spearman rho = 0.5 over 9 (top1, Elo) points from 2
  candidate models — descriptive only, **not causal evidence** (n models = 2). The 100 ms
  resolution above is the stronger evidence: more eval60-accurate weights are not
  necessarily stronger, and strength gains must be measured by play.
- Label quality, class balance and convergence were diagnosed in Phase 7
  (`artifacts/phase7/wdl_diagnosis.json`); the Phase 8 view adds per-phase slices and does
  not change that conclusion.

## 5. GM-v4 style experiment (`configs/phase8_style_gm_v4_data.yaml`, `configs/phase8_style_gm_v4.yaml`)

- StyleNet dataset rebuilt from the verified, game/player-disjoint GM-v4 broadcast splits:
  267,630 train / 12,272 val / 9,027 test positions (`artifacts/phase8/style/gm_style_dataset_v4.npz`).
- CPU training (H64, seed 202606, 6 epochs): test type accuracy 0.696, macro-F1 0.637
  (`artifacts/phase8/style_gm_v4/metrics.json`).
- Independent evaluation on the GM-v4 test split with the Phase 5 soundness probe
  (`configs/phase8_style.yaml`, `artifacts/phase8/style_report.json`):

| style model | policy top-1 | policy CE | type acc |
|---|---|---|---|
| phase3_style (released head) | 0.1394 | 3.164 | 0.644 |
| gm_style_v3 | 0.1447 | 3.036 | 0.698 |
| gm_style_v4 | 0.1447 | 3.045 | 0.696 |

- **No successful GM-style-learning claim is made**: GM-v4 matches GM-v3 (policy top-1
  0.145 vs 0.145) and does not beat it on soundness. Style learning remains separate from
  strength; no style head is promoted. GPU-scale training stays deferred until hardware
  is available.

## 6. Technology exploration

`docs/novazero/research/PHASE8_TECHNOLOGY_UPDATE.md` surveys what changed since Phase 1:
data quality/re-scoring now drives more gains than architecture; MoE NNUE
(material-phase experts) is proven (+27.3 ± 8.3 Elo in Triumviratus Consilium). Decision:
prototype a 2-expert phase-conditioned output head on the frozen eval sets in a future
phase; keep ablation-first adoption; no complexity without a measured win.

## 7. Promotion decision (`artifacts/phase8/promotion_decision.json`)

**Not promoted.** Requirements not met: no consistent strength improvement (the 100 ms
edge failed to replicate), the candidate still trails Phase 5 on eval60 (0.500 vs 0.567),
and ablation differences are within wide CIs. Phase 5 `release/NovaZero2_GMStyle/` stays
official; Phase 7 candidate remains experimental. Reproducibility: every match has its
config, PGN, JSON report and log under `artifacts/phase8/`; summary in
`artifacts/phase8/results_summary.json`.

## 8. What remains open

- GPU training (union_v3 + GM-v4 at scale, phase-conditioned head prototype).
- More games per ablation cell (64-game CIs are ±60 Elo; only the no_neural effect is
  individually decisive).
- Longer budgets (movetime ≥ 1 s) and additional SPRT-graded candidates.
