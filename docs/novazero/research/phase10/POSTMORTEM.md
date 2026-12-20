# Phase 10 — Phase 9 postmortem and repository audit

Date: 2026-12-19. Source of truth: `artifacts/phase10/audit.json`,
`artifacts/phase10/dataset_structure.json`, `artifacts/phase10/calibration.json`,
`artifacts/phase9/results_summary.json`, `docs/novazero/research/PHASE9_REPORT.md`.

## Phase 9 conclusion stands

Phase 9 ended with `no_promotion` (`artifacts/phase9/promotion_decision.json`).
Phase 5 (`release/NovaZero2_GMStyle/`) remains the official release; all Phase 9
candidates remain experimental. Preservation check: 15/15 Phase 5-9 baseline hashes
match the Phase 9 manifest (`artifacts/phase10/audit.json`, field `preservation`).
Phase 5 primary weights SHA-256:
`911d0d694bd3ad8adff92ec6a44a2f78f4510c5d9f8d6c6fd8adcd0018e8a9f7`.

## Corrections to Phase 9 claims (evidence-backed)

1. **Endgame share error.** Phase 9 reported `union_v3` as ~0.9% endgame positions.
   Direct sampling shows 9.06% for `union_v3` train and 11.49% for val
   (material <= 22); 0.94% (train) / 0.71% (test) is the `data_gm_v4` share, and
   `gm_broadcast_v4` is ~14.4%. The "0.9%" claim conflated v4 with the union.
2. **Calibration confound.** Phase 7/8/9 candidate exports are raw logits, while the
   Phase 5 release weights have temperature calibration baked in (phase5 h64
   T=2.0616, h32 T=1.9127). Phase 9 reports quoted validation-fitted calibrated
   metrics but benchmarked raw exports against a calibrated opponent. Candidate
   architecture was therefore confounded with evaluation scale in all
   candidate-vs-Phase-5 matches.
3. **Style audit interpretation.** The unguarded style argmax loses 57.85 cp on
   average against a GM reference whose own moves average 39.24 cp; the guard brings
   the engine choice to 7.34 cp mean loss. The "0/24 moves changed" figure was a
   pre-fix configuration artifact; the post-fix audit changed 9/24 moves.
4. **Ablation uncertainty.** 96-game ablations carry +/-50-75 Elo CIs. Only the
   no-neural (-237.5) and head_off (+106.3) effects are clearly outside noise;
   style (+32.7 then -49.2), secondary (+16.3), check extension (-10.9) and policy
   (+38.2) are not resolved and must not be claimed as positive or negative.

## Repository and data audit (Phase 10)

- Hardware: 16 CPU, ~12 GB RAM, no GPU; CPU-only training/benchmarking.
- Datasets: hashes and manifests present for union_v3, data_gm_v4, gm_broadcast_v4;
  licenses CC0-1.0 / CC-BY-SA-4.0; 0 game-hash leakage between train/val/test;
  placement overlaps (5-9 rows) are opening transpositions.
- Density: 97.5-97.8% of rows are consecutive-ply adjacent; 3.4k-7.4k games per
  training split produce 170k-407k rows (see `DATASET_RESEARCH.md`).
- Tests: `pytest.ini` restricts collection to `tests/` and ignores `tools/`, keeping
  vendored Lc0 protobuf tests out of NovaZero's suite.
- Phase 9 open technical debt: coarse latency microbenchmark (3 positions),
  raw-vs-calibrated export mismatch, and no GPU-scale training performed.

## What Phase 10 tested in response

- **E10-1**: exp(T) refit on `union_v3` val across 7 exports + frozen eval
  (`calibration.json`) + three 6000-node matched matches. Result: calibration does
  not improve and generally lowers 6000-node score vs Phase 5.
- **E10-2**: pre-registered WDL-temperature dose-response T=0.5/0.75/4.0 on
  gate_draw05 (6000 nodes, 96 games each) to test whether sharpening helps search.
- **E10-3**: shared+draw-weight factorial control to separate draw weighting from
  gated experts at 6000 nodes.
