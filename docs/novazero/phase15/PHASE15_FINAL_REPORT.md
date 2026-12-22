# NovaZero Phase 15 — Final Report

Date: 2026-12-22 (UTC). Scope: autonomous research, diagnosis, redesign and experimental
development of NovaZero Phase 15 on top of Phase 13 stable and Phase 14. All Phase 15 work is
isolated under `experimental/phase15/`, `configs/phase15_*`, `artifacts/phase15/`,
`docs/novazero/phase15/` and `tests/test_phase15.py`; `release/`, `artifacts/phase13/`,
`artifacts/phase14/` and the stable registry are unchanged. Phase 15 is experimental and **was not
promoted** to the stable release.

## 1. Outcome

**Selected Phase 15 candidate: `phase15_e3`** — `shared_mirror` input layout (colour-shared and
horizontally mirrored features), ReLU, H128/H2=32, 40 epochs (best epoch 18).
Model: `artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15`,
sha256 `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3`, 114,881 parameters
(49% fewer than the legacy 225,473).

Headline result (6000 nodes per move, 400 colour-reversed paired-opening games, nz15 binary on
both sides, 0 forfeits/illegal moves/overruns):

| Comparison | Score | Elo (95% CI) |
|---|---:|---|
| E3 vs Phase 13 stable (`NovaZero3_GMStyle`, nz13 model) | 65.50% (230-64-106) | **+95.2 [62.6, 128.3]** |
| E3 nz15 binary vs Phase 13 release nz13 binary | 70.75% (266-34-100) | +140.0 [105.1, 175.9] |
| E3 vs clean E1 (same nz15 binary) | 60.00% (210-60-130) | +61.0 [29.0, 93.5] |
| E3 nz15 vs clean E1 nz14 binary | 61.50% (214-64-122) | +69.8 [37.7, 102.3] |
| E3 vs E2 (same binary, H3 direct test) | 210-58-132 | +59.8 [27.6, 92.2] |
| E3 vs Phase 13 stable, 1+0 (`clock:60+0`, 40 games) | 63.75% (21-9-10) | +79.3 [−19.0, +182.0] |
| E3 vs Phase 13 stable, 3+0 (`clock:180+0`, 40 games) | 80.00% (30-4-6) | +212.6 [96.7, 344.4] |

Offline and frozen-benchmark gains (vs Phase 13 stable → clean E1 → E3):

- `test_b4_clean` MAE: 143.77 → 145.89 → **135.38 cp**
- `test_b3` MAE: 135.49 → 136.70 → **130.42 cp**
- `test_v4` MAE: 170.18 → 170.93 → 164.42 cp
- Frozen benchmark (`tactical_endgame_v1.json`, 1,131 positions, 6000 nodes): exact 48.72% →
  51.90% → 49.43%; top-3 70.82% → 72.50% → **76.48%**; mean cp loss 188.55 → 163.48 → **161.60**;
  blunders >300 cp 11.14% → 8.49% → 8.31%.
- Performance budget (30 positions): 1,153,846 NPS (min 866,309), mean depth 5.83 (min 5.6),
  movetime-100 wall 91.3 ms (max 110) — pass.

Full per-candidate table, hypothesis outcomes and limitations:
`docs/novazero/phase15/PHASE15_RESULTS.md`.

## 2. Diagnosis and design (summaries)

- `PHASE15_DIAGNOSIS.md`: root causes identified in Phase 13/14 — disjoint white/black embedding
  halves and no horizontal symmetry waste half the feature capacity; the dead countermove
  heuristic (`prev_move = MOVE_NONE` never updated in `run()`/root loop) left move-ordering gains
  on the table; training schedule and activation choices were untested under 40 epochs.
- `PHASE15_RESEARCH.md`: surveyed NNUE input layouts, symmetry, bounded activations (SCReLU,
  CReLU), capacity scaling, endgame-target weighting, WDL/auxiliary heads and search fixes.
- `PHASE15_ARCHITECTURE.md`: nz15 engine (`experimental/phase15/engine/`, namespace `nz15`,
  `TARGET=nz15`), `NZ15NNU1` model format with layouts 0–4 and activations 0–2, UCI option
  `CounterMove`, and the legacy nz13/nz14 loaders kept byte-exact for backward compatibility.
- `PHASE15_EXPERIMENT_PLAN.md`: hypotheses H1–H7, fixed evaluation protocol, acceptance
  criteria, and the match/time-control rules.

## 3. Experiments executed

1. **Training campaign** (`artifacts/phase15/models/`, configs `configs/phase15_*.yaml`): 7
   models E1–E7, 40 epochs each on the clean 734,709-row training set; best epoch/val recorded
   in each `model_card.json`.
2. **Evaluation** (`evaluate_candidates15.py --offline --benchmark --perf`): all 9 entries
   (`phase13_stable`, `phase14_clean_e1`, E1–E7) in `artifacts/phase15/eval/summary.json`.
   Four candidates (E4, E5, E6, E7) fail the performance budget; E1, E2, E3 pass.
3. **Matches** (`run_matches15.py` on `match_v2`, resumable): 9 fixed-node 400-game matches plus
   two 40-game clock sanity matches for E3; all artifacts in `artifacts/phase15/matches/`.
4. **Selection**: E3 meets every acceptance criterion (see RESULTS.md §2) and is the strongest
   candidate head-to-head; recorded in `artifacts/phase15/registry.json` with model hashes.

Notable negative/intermediate findings:

- H1 schedule-only (E1 legacy vs clean E1): mixed, not a win on `test_v4`/val/benchmark.
- E2 (shared) greatly improves offline metrics, but is statistically level with clean E1 in play
  (−3.1 Elo, CI [−35.5, +29.2]); offline MAE/cp-loss alone is a poor strength proxy.
- E3's mirror symmetry (H3) converts offline gains into +59.8 Elo over E2 and +95.2 over Phase 13
  stable.
- E5 (H256) has the best offline test MAE (`test_b3` 125.82, `test_b4_clean` 133.61) but NPS drops
  to 491,803 (57% of threshold) and its match score vs Phase 13 stable is +46.9 [15.0, 79.0],
  below E3.
- H7 CounterMove on/off ablation (same E2 net, 400 games): +13.6 Elo [−16.5, +43.7], positive but
  not significant (~3,100 games needed for 80% power at this effect). The fix is kept, gated by
  the UCI `CounterMove` option, with parity tests when disabled.

## 4. Verification (run on the final tree)

- `python3 experimental/phase15/tools/verify_phase15.py` — **PASS** (exit 0, report in
  `artifacts/phase15/verify_report.json`): baselines untouched, all six Phase 15 docs present,
  `tests/test_phase15.py` passes, registry/model hashes consistent, all seven candidate cards
  valid, selected candidate has passing perf + frozen benchmark + match summaries (including
  both clock matches), nz15 answers `uci` and evaluates the model. One tool-side fix was needed:
  `verify_phase15.py` had a truncated expected SHA-256 prefix for the frozen benchmark with an
  extra hex digit; the benchmark file itself is unchanged (git clean) and its full hash is
  `1a9d1fbb92f233096f2cda53f522f7414034f015eb99034ad5f99c981d2e7a0c`.
- `python3 -m pytest -q tests/test_phase15.py` — **12 passed** (engine build/UCI, NZ15NNU1
  format/layout/activation tests, legacy parity).
- `python3 -m pytest -q` (full suite, final tree) — **201 passed** in 58.77 s, exit 0.
- Results are reproducible with the commands below (all resumable, skip finished artifacts).

```bash
# Build engine (nz15)
make -C experimental/phase15/engine
# Train candidates (skips candidates that already have model_card.json)
python3 -m experimental.phase15.tools.run_campaign \
  configs/phase15_h128_legacy_e40.yaml configs/phase15_e2_h128_shared_relu_e40.yaml \
  configs/phase15_e3_h128_shared_mirror_relu_e40.yaml configs/phase15_e4_h128_shared_mirror_screlu_e40.yaml \
  configs/phase15_e5_h256_shared_mirror_screlu_e40.yaml configs/phase15_e6_h128_shared_mirror_screlu_endgame2_e40.yaml \
  configs/phase15_e7_h128_shared_mirror_crelu_e40.yaml
# Offline + frozen benchmark + perf for all candidates and baselines
python3 -m experimental.phase15.tools.evaluate_candidates15 \
  --candidate phase13_stable=release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13 \
  --candidate phase14_clean_e1=artifacts/phase14/models_clean/exp_hyb_h128_sf12/nnue.nz14 \
  --candidate phase15_e3=artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15 \
  --offline --benchmark --perf
# Selected candidate vs Phase 13 stable (resumable)
python3 -m experimental.phase15.tools.run_matches15 \
  --name e3_vs_p13 --out artifacts/phase15/matches/e3_vs_p13 \
  --cand-eval artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15 \
  --opp-eval release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13 \
  --games 400 --workers 2 --tc nodes:6000
# Verification
python3 experimental/phase15/tools/verify_phase15.py
```

(Exact candidate list for the eval command is in `artifacts/phase15/eval/summary.json`; the
match commands used are recorded in `artifacts/phase15/logs/matches_all.log`.)

## 5. Recommendation and next steps

1. Adopt `phase15_e3` as the Phase 15 experimental candidate (registered in
   `artifacts/phase15/registry.json`). Do not promote to stable in this phase: stable release
   remains `release/NovaZero3_GMStyle/` (v3.0.0).
2. If promotion is desired, run a larger 3+0 time-control gauntlet (≥200 games) vs the stable
   release binary, add the `NZ15NNU1` model to the release workflow, and re-run
   `verify_phase15.py` plus the full test suite.
3. Optional follow-ups: larger H7 CounterMove ablation (~3,100 games); evaluate a hybrid
   `shared_mirror` + endgame weighting without SCReLU (E6 combined two changes and failed
   budget); investigate why H256 (E5) accuracy gains do not translate into more Elo (likely the
   NPS penalty and fixed-node sampling).
4. The time-control sanity matches cover only 40 games per control; a larger 3+0 gauntlet
   (≥200 games) is recommended before promotion.
