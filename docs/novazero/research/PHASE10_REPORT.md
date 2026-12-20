# NovaZero Phase 10 report — architecture evolution & Grandmaster-level intelligence

Date: 2026-12-19. Status: complete, experimental research phase, **no candidate promoted**.
Official release: `release/NovaZero2_GMStyle/` (Phase 5, unchanged).
Machine-readable results: `artifacts/phase10/results_summary.json`,
`artifacts/phase10/experiment_registry.json`,
`artifacts/phase10/promotion_decision.json`.

## 1. Executive summary

Phase 10 asked two separate questions: (A) can a change in evaluation, scale or
architecture produce a reproducible playing-strength gain over Phase 5, and (B) is a
Grandmaster-like playing identity measurable and achievable. This phase tested the
mechanism left open by Phase 9 — the evaluation-scale mismatch between uncalibrated
candidate exports and the calibrated Phase 5 release — with a pre-registered
dose-response screen, a factorial architecture control and a pre-registered
higher-budget confirmation.

**Decision: no_promotion.** Phase 5 remains official; all Phase 9/10 candidates stay
experimental. The WDL-scale effect is real at 6000 nodes but does not confirm at
12000 nodes or 100 ms/move:

- E10-1: fitting WDL temperature on validation (the calibration fix) improves GM
  validation CE/ECE but lowers matched score in every controlled pair (gate_draw05
  −43.7 ± 37.1, phase7 −0.0 ± 40.1, shared −73.5 ± 41.8 vs Phase 5 at 6000 nodes).
- E10-2: sharpening raw logits improves the 6000-node screen (T=0.5 +88.7 ± 38.6,
  T=0.75 +88.7 ± 49.0, T=1.0 raw +58.5 ± 33.7, T=2.51/4.0 −43.7).
- E10-3: the Phase 9 gain comes from draw weighting, not expert gating. A shared MLP
  with the draw recipe (`shared_draw05`) scores +58.5 ± 44.6 (28-56-12), the same
  mean as gated+draw.
- E10-4: pre-registered confirmation of T=0.5 and T=0.75 against Phase 5 failed at
  every budget: T=0.5 +10.9 ± 34.0 (12000 nodes) and −58.5 ± 53.3 (100 ms);
  T=0.75 +29.0 ± 40.0 and −10.9 ± 53.6. All 95% CI lower bounds are below zero.

Objective B (Grandmaster identity) remains unproven: the style-guided move selector
still needs the centipawn margin guard, and no identity metric separates NovaZero from
the GM reference beyond the documented dispersion result; no claim of GM strength or
GM identity is made.

## 2. Preservation

`artifacts/phase10/preservation/baseline_hashes.json` hashes 16 frozen Phase 5–9 files
(official release weights and manifest, Phase 7/8/9 summaries and decisions, Phase 9
investigation outputs, Phase 9 gate_draw05 benchmarks, PHASE9_REPORT). All 16 match,
the Phase 9 15-file baseline hash set still matches, and
`release/NovaZero2_GMStyle/` is present and untouched. No historical artifact was
overwritten; Phase 10 outputs live under `artifacts/phase10/` and its own configs.

## 3. Phase 9 audit corrections (`artifacts/phase10/audit.json`)

- All 15 Phase 5–9 baseline hashes verified; no game-level leakage between splits.
- Dataset material mix corrected: `union_v3` is ~9.1 % endgame train / ~11.5 % val
  (material ≤ 22); the earlier "0.9 %" figure was `data_gm_v4` (~0.9 %).
- Calibration confound identified: Phase 9 candidate exports emitted raw softmax while
  Phase 5 release weights had been temperature-calibrated (T≈4.77), so part of the
  Phase 9 delta could be scale rather than architecture. This drove E10-1/E10-2.

## 4. E10-1: calibration experiment

`novazero/phase10_calibration.py`, `configs/phase10_calibrate.yaml`,
`artifacts/phase10/calibration.json`, matched 96-game matches at 6000 nodes
(`artifacts/phase10/benchmarks/cal_*.json`). Refitting temperature on `union_v3` val
improved GM-domain CE/ECE (e.g. p9_gate_draw05 1.2769 → 1.1222 CE, .2156 → .0869 ECE)
but lowered playing score in all three controlled pairs versus the raw export:

| Pair | Raw vs Phase 5 | Calibrated vs Phase 5 |
|---|---:|---:|
| gate_draw05 | +58.5 ± 33.7 (20-72-4) | −43.7 ± 37.1 (8-68-20) |
| phase7_candidate | +32.7 ± 41.8 | −0.0 ± 40.1 (16-64-16) |
| p9_shared | −58.5 ± 39.5 | −73.5 ± 41.8 |

Verdict: better calibration is not a playing-strength fix; WDL scale is coupled to
search. TDR-10-02 updated.

## 5. E10-2: WDL temperature dose-response (6000 nodes, 96 matches each)

Pre-registered in `artifacts/phase10/preregistration.json`; identical 12 openings across
all cells; zero overruns/forfeits.

| T (gate_draw05) | WDL | Score | Elo ± CI | SPRT |
|---|---|---:|---:|---|
| 0.5 | 28-64-4 | 0.625 | +88.7 ± 38.6 | disabled |
| 0.75 | 36-48-12 | 0.625 | +88.7 ± 49.0 | disabled |
| 1.0 raw | 20-72-4 | 0.583 | +58.5 ± 33.7 | disabled |
| 2.5093 cal | 8-68-20 | 0.438 | −43.7 ± 37.1 | disabled |
| 4.0 | 12-60-24 | 0.438 | −43.7 ± 42.3 | disabled |

Direction is consistent (sharper better at 6000 nodes), but the screen is not strictly
monotonic and is screening only; E10-4 tests it at higher budgets.

## 6. E10-3: shared vs gate × draw-weight factorial (6000 nodes)

Pre-registered in `artifacts/phase10/preregistration_e10_3.json`; trained
`artifacts/phase10/models/shared_draw05` (only change from `configs/phase9_shared.yaml`
is `wdl_class_weights [1.0, 0.5, 1.0]`; 600 steps, 68.5 s, best val step 200,
logloss 1.13171).

| Architecture | Draw weights | WDL | Elo ± CI |
|---|---|---:|---:|
| shared (`p9_shared`) | no | 8-64-24 | −58.5 ± 39.5 |
| gated (`p9_gate_draw05`) | yes | 20-72-4 | +58.5 ± 33.7 |
| shared (`shared_draw05`) | yes | 28-56-12 | +58.5 ± 44.6 |

Draw weighting explains the screen gain; gating does not add on top of it. TDR-10-04.

## 7. E10-4: pre-registered confirmation (96 matches per cell)

Pre-registered in `artifacts/phase10/preregistration_e10_4.json`; configs
`configs/phase10_confirm_{T050,T075}_{nodes12000,movetime100}.yaml`; same 12 openings,
same Phase 5 opponent command as the screens; zero overruns and zero forfeits.

| Arm | Budget | WDL | Score | Elo ± 95% CI | CI lower | Mean ms/move |
|---|---|---|---:|---:|---:|---:|
| T=0.5 | 12000 nodes | 13-73-10 | 0.5156 | +10.9 ± 34.0 | −23.1 | 30.6 |
| T=0.5 | 100 ms | 20-40-36 | 0.4167 | −58.5 ± 53.3 | −111.8 | 67.5 |
| T=0.75 | 12000 nodes | 20-64-12 | 0.5417 | +29.0 ± 40.0 | −11.0 | 30.3 |
| T=0.75 | 100 ms | 27-39-30 | 0.4844 | −10.9 ± 53.6 | −64.5 | 67.6 |

No arm has a positive 95% CI lower bound at either confirmation budget (both arms'
6000-node screens had positive CI lower bounds: +50.1 for T=0.5 and +39.7 for T=0.75).
The 6000-node edge shrinks at 12000 nodes and
turns negative at 100 ms, matching the Phase 9 gate_draw05 100 ms result
(−62.2 ± 54.8). Promotion rule and result: `artifacts/phase10/promotion_decision.json`
(decision `no_promotion`, failing checks T050/T075 × nodes12000/movetime100).

## 8. Dataset structure audit (`novazero/phase10_data_audit.py`)

`artifacts/phase10/dataset_structure.json`: rows in `union_v3` train are 97.5 %
consecutive-ply adjacent (mean 55.3 rows/game, max 136); global placement duplicates
0.25 %; within-game placement repeats 0.03 %. `gm_broadcast_v4` train is 98.1 %
consecutive-ply adjacent (mean 77.7 rows/game). Effective sample diversity is far below
row count; future data work should add game-level sampling/stride and metadata at
extraction rather than oversampling or duplicating rows (TDR-10-05).

## 9. Research documentation and external references

All Phase 10 research docs exist under `docs/novazero/research/phase10/`:
`ENGINE_ECOSYSTEM`, `NEURAL_ARCHITECTURES`, `SEARCH_ALGORITHMS`, `TRAINING_METHODS`,
`DATASET_RESEARCH`, `HUMAN_GM_INTELLIGENCE`, `HYBRID_ARCHITECTURES`,
`PERFORMANCE_ENGINEERING`, `TECHNOLOGY_DECISIONS`, `POSTMORTEM`.
References include Stockfish NNUE architecture/history, nnue-pytorch incremental and
quantization constraints, Leela Chess Zero value-head training, Maia-2 human-likeness
protocol (opponent/reference only — never a trainer or data source), and the Lc0
transformer progress report. Lc0 could not be built here (Meson WrapDB 403 via the
workspace proxy), so Maia-1 opponents remain unavailable.

## 10. Decisions

- TDR-10-01: Phase 5 remains official; nothing promoted.
- TDR-10-02: Post-hoc temperature calibration is not a strength fix.
- TDR-10-03: Evaluation scale is a search-coupled hyperparameter; the E10-4
  confirmation refutes a budget-durable gain from sharper logits.
- TDR-10-04: Shared MLP is preferred over gated/expert heads on current data; draw
  weighting is the effective ingredient from the Phase 7/9 recipe.
- TDR-10-05: Dataset quality/moderation plan recorded.
- TDR-10-06: Style guard stays soundness-first; GM identity objective unproven.
- TDR-10-07: External licenses/access constraints recorded.
- TDR-10-08: Verification discipline.

## 11. Verification on the final tree

- `python3 -m pytest -q` — 118 passed (includes new promotion-rule tests in
  `tests/test_phase10.py`).
- `python3 -m compileall -q novazero evals` — clean.
- `make -C native clean && make -C native` — clean build, `libnovazero.so` rebuilt.
- NumPy/native parity and determinism covered by `tests/test_native.py` and
  `tests/test_phase9.py` (all passed); UCI smoke with repeated depth-4 search is
  deterministic for Phase 5, `shared_draw05`, T050 and T075 exports.
- `python3 -m novazero.phase10_summary` — preserves 16/16 baselines, writes
  results_summary/experiment_registry/promotion_decision.

## 12. Open limitations

- No GPU in this environment: GPU-scale training and full union_v3+GM-v4 retraining
  were not run (`python3 -m novazero.train --config configs/phase10_shared_draw05.yaml`
  runs CPU-scale only in ~70 s for 600 steps).
- Lc0/Maia-1 build blocked by proxy 403 on `wrapdb.mesonbuild.com`; no Maia opponent
  matches in this phase.
- 96 games per confirmation cell gives ±34–54 Elo CIs; the screen is a screen, not a
  strength claim. Any future candidate needs the same pre-registered multi-budget
  protocol.
- GM-strength (Objective A) and GM-identity (Objective B) targets are not reached:
  the best candidates are not measurably stronger than Phase 5, and no identity claim
  is supported.
