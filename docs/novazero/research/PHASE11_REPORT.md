# NovaZero Phase 11 report

Date: 2026-12-19. Status: complete. Decision: **`no_promotion`**.
Official release remains `release/NovaZero2_GMStyle/` (Phase 5); no historical
artifact, checkpoint, dataset, release or benchmark was overwritten or deleted.

## 1. Objective and preservation

Phase 11 audited Phase 10, ran controlled experiments isolating the Phase 10
evaluation-scale/style-margin confound, tested a game-capped training split,
and built a separate GM-identity evaluation framework. Every experimental arm
was a 6000-node screen unless explicitly labelled otherwise.

Preservation checks (`artifacts/phase11/audit.json`,
`artifacts/phase11/preservation_report.json`):

- 16/16 Phase 10 baseline hashes match.
- 58 Phase 5-10 baseline files hashed into
  `artifacts/phase11/preservation/baseline_hashes.json` (SHA-256
  `56d83716e6335456da84791590df7dff9769faf962fa5a39c26b90b761953d48`);
  all match at the final check (`ok: true`).
- Official release manifest weights (`nnue_primary`, `nnue_secondary`,
  `style_head`) all valid (`weights_ok: true`).
- Hardware: Linux x86-64, 16 CPUs, Python 3.11.2, PyTorch 2.16.0+cpu,
  CUDA unavailable.

## 2. Phase 10 postmortem

### 2.1 Style-margin confound

All 11 Phase 10 benchmark configurations enabled `--style`, and the UCI default
`ObjectiveMarginCp` is 40. The margin is measured on WDL-derived centipawns, so
changing WDL temperature or draw weighting changes how many root moves fall
inside the fixed 40 cp style band. `artifacts/phase11/diagnostics.json`
measured candidate-set width on 120 frozen positions:

| Model | Validation CE | Candidates within 40 cp | Gap at 40 cp (cp) |
|---|---:|---:|---:|
| phase5_official | 1.1898 | 5.17 | 25.5 |
| p9_gate_draw05_raw | 1.1319 | 2.71 | 39.6 |
| p10_shared_draw05_raw | 1.1317 | 2.79 | 39.7 |
| p10_T050 | 1.4505 | 1.62 | 83.8 |
| p10_T075 | 1.2184 | 2.11 | 54.2 |
| p10_T400 | 1.0657 | 20.38 | 8.9 |

At controlled margins, T=4.0 at 15 cp gives 5.02 candidates (close to Phase 5's
5.17) and T=0.5 at 160 cp gives 5.92. Validation calibration therefore ranks
models differently from search-compatible candidate width and playing strength.

### 2.2 Search diagnostics

On 30 frozen positions (`artifacts/phase11/diagnostics.json`), Phase 5 is
roughly 1.45M nps and reaches depth 3.03 at 6000 nodes, 3.47 at 12000 nodes and
6.00 at 100 ms (~148k nodes). H64 candidates run at ~1.10-1.16M nps, reach
depth ~2.70 / 3.30 / 6.07-6.33, and search ~105-110k nodes at 100 ms. Score
spread (std, cp) at 6000 / 12000 / 100 ms:

| Model | 6000 nodes | 12000 nodes | 100 ms |
|---|---:|---:|---:|
| phase5_official | 77.5 | 67.6 | 45.5 |
| p9_gate_draw05_raw | 89.0 | 103.9 | 74.6 |
| p10_T050 | 187.9 | 213.0 | 118.3 |
| p10_T400 | 21.7 | 24.9 | 87.4 |

The sharp WDL scale produces much higher score variance and lower effective
search consistency, which explains why calibration improvements at T=0.5/T=4.0
did not translate into fixed-node or fixed-time strength.

## 3. Controlled experiments

All Phase 11 matches used 96 games, paired openings, colour balance, zero
forfeits/overruns, opponent Phase 5 at the stated budget unless noted.
Positive Elo means the candidate scored better than Phase 5.

| Experiment / arm | TC | Style (margin) | W-D-L | Elo ± CI95 | Artifact |
|---|---|---|---:|---:|---|
| T=0.5 objective-only | 6000 nodes | off | 20-64-12 | +29.0 ± 40.0 | `obj_T050_nodes6000.json` |
| T=0.75 objective-only | 6000 nodes | off | 28-56-12 | +58.5 ± 44.6 | `obj_T075_nodes6000.json` |
| T=0.5 objective-only | 12000 nodes | off | 8-60-28 | -73.5 ± 41.8 | `obj_T050_nodes12000.json` |
| T=0.75 objective-only | 12000 nodes | off | 20-56-20 | 0.0 ± 44.9 | `obj_T075_nodes12000.json` |
| T=0.5 objective-only | 100 ms | off | 27-32-37 | -36.3 ± 56.9 | `obj_T050_movetime100.json` |
| T=0.75 objective-only | 100 ms | off | 22-44-30 | -29.0 ± 51.2 | `obj_T075_movetime100.json` |
| cap32 draw05 | 6000 nodes | off | 24-56-16 | +29.0 ± 44.8 | `cap32_obj_nodes6000.json` |
| cap32 draw05 | 6000 nodes | on (40) | 20-68-8 | +43.7 ± 37.1 | `cap32_style_nodes6000.json` |
| T=0.5 widened margin | 6000 nodes | on (160) | 24-52-20 | +14.5 ± 47.0 | `T050_margin160_nodes6000.json` |
| T=4.0 narrowed margin | 6000 nodes | on (15) | 20-64-12 | +29.0 ± 40.0 | `T400_margin15_nodes6000.json` |

Phase 10 reference (style on, margin 40): T=0.5 6000 nodes +88.7 ± 38.6, 12000
nodes +10.9 ± 34.0, 100 ms -58.5 ± 53.3; T=0.75 6000 nodes +88.7 ± 49.0, 12000
nodes +29.0 ± 40.0, 100 ms -10.9 ± 53.6; T=4.0 6000 nodes -43.7 ± 42.3.

Conclusions:

- **E11-0 (audit)**: confirmed style-margin confound and candidate-width scale
  mismatch; calibration and playing strength are separate objectives.
- **E11-1 (objective-only temperature)**: removing style removes the Phase 10
  6000-node gain at higher budgets. T=0.5 is negative at both 12000 nodes and
  100 ms; T=0.75 is neutral at 12000 nodes and negative at 100 ms. No objective
  arm is positive at both confirmation budgets.
- **E11-2 (game-capped data)**: cap32 retains all 7,372 games at 215,789 rows
  (52.96%), median 32 rows/game, zero duplicate FENs and zero train/val
  game-hash overlap. Validation logloss worsens to 1.1548 vs 1.1317 for full
  `shared_draw05`; match screens (+43.7 style-on, +29.0 objective-only) do not
  beat full-data `shared_draw05` (+58.5 style-on at 6000 nodes in Phase 10) and
  have no 12000-node/100 ms confirmation.
- **E11-3 (margin controls)**: bidirectional controls support candidate width as
  the mechanism in style-on matches. Narrowing T=4.0 from 40 to 15 cp moves
  -43.7 to +29.0; widening T=0.5 from 40 to 160 cp moves +88.7 to +14.5. Both are
  screening arms only.
- **E11-4 (GM identity)**: separate evaluation framework delivered; see §5.
- **E11-5 (preservation)**: all baselines and official release intact.

## 4. Training and dataset findings

- `union_v3` train: 407,451 rows / 7,372 games, median 51 rows/game, max 136,
  0 duplicate FEN rows. Validation: 18,871 rows / 328 games, 9 duplicate FEN
  rows, zero train/val game overlap.
- `union_v3_cap32` train: 215,789 rows / 7,372 games, median 32, max 32, 0
  duplicate FEN rows. Domain balance shifts from 168,737/238,714 to
  116,455/99,334.
- Phase 11 cap32 shared draw05 run: 318 steps, 39.02 s CPU, final validation
  logloss 1.154842, WDL Brier 0.687638, policy CE 3.044601, policy top-1
  0.152085. The model is stored in `artifacts/phase11/models/cap32_shared_draw05/`
  and is experimental only.
- No GPU-scale training was run (CUDA unavailable). The cap32 experiment is a
  CPU-scale screen at the established recipe, not a compute-scaled result.

## 5. GM intelligence and style evaluation

`artifacts/phase11/gm_eval.json` evaluates every model head on frozen
`v4_test` (7,064 positions) and `gm_v3_test` (7,774 positions).

Policy metrics on `gm_v3_test` (top-1 / top-3 / MRR / CE / entropy / WDL CE /
mean draw probability):

| Model | top1 | top3 | MRR | CE | entropy | WDL CE | draw |
|---|---:|---:|---:|---:|---:|---:|---:|
| phase5_official | 0.1648 | 0.3365 | 0.3101 | 2.986 | 2.858 | 1.3445 | 0.164 |
| p9_gate_draw05_raw | 0.1638 | 0.3400 | 0.3100 | 2.972 | 3.004 | 1.2769 | 0.183 |
| p10_T050 | 0.1638 | 0.3400 | 0.3100 | 2.972 | 3.004 | 1.7286 | 0.110 |
| p10_T400 | 0.1638 | 0.3400 | 0.3100 | 2.972 | 3.004 | 1.1052 | 0.289 |
| p11_cap32_draw05 | 0.1374 | 0.3047 | 0.2811 | 3.045 | 3.049 | 1.3194 | 0.151 |

On `v4_test`: top-1 0.2255 (Phase 5), 0.2061 (raw/T050/T400), 0.1731 (cap32);
WDL CE 0.9116, 0.9163, 1.0365, 1.0070, 0.8816 respectively.

Regret against Stockfish depth 10 on 32 frozen `gm_v3_test` positions
(`human_top` is the human move; policy-head argmax is unsearched):

| Model | mean cp loss | median | p90 | >100 cp rate | >200 cp rate |
|---|---:|---:|---:|---:|---:|
| phase5_official | 414.75 | 456.5 | 884.3 | 0.625 | 0.5625 |
| p9_gate/raw | 684.03 | 373.5 | 822.7 | 0.656 | 0.531 |
| p10_T050 / p10_T400 | 684.03 | 373.5 | 822.7 | 0.656 | 0.531 |
| p11_cap32_draw05 | 782.44 | 588.5 | 1011.6 | 0.6875 | 0.59375 |
| human_top | 9.28 | 0.5 | 37.6 | 0.0 | 0.0 |

Temperature changes only WDL calibration of the shared policy head, so policy
metrics are identical for raw/T050/T400. The policy head remains weak as a
standalone move predictor; search is doing most of the objective work. Phase 11
cap32 regresses GM top-1 agreement by 0.0274 and regret by ~99 cp versus Phase 5,
and is recorded as a negative result for human-style quality.

## 6. Architecture, search and training recommendations

Full detail is in `docs/novazero/research/phase11/`:

- `RESEARCH_REPORT.md` — audit, diagnostics and experiment synthesis.
- `ARCHITECTURE_COMPARISON.md` — NNUE/H64, ResNet/CNN, transformer/attention,
  MoE and hybrid trade-offs; H64 CPU inference remains the constraint.
- `SEARCH_RESEARCH.md` — PVS/LMR/quiescence/TT analysis, belief/time management,
  candidate-width coupling, deterministic validation.
- `TRAINING_RESEARCH.md` — draw weighting, WDL temperature, game-capped splits,
  calibration vs strength separation.
- `GM_INTELLIGENCE_RESEARCH.md` — separate GM-identity metrics and human-like
  decision framework.
- `DATASET_RESEARCH.md` — corpus audit, game-capped results and acquisition
  validation plan.
- `TECHNOLOGY_DECISIONS.md` — DDR-11 decisions and reasons.

Highest-value next steps with current evidence: (1) improve policy head quality
on verified GM data rather than temperature-only tuning; (2) test a
search-compatible WDL scalarization that is invariant to candidate-width style
selection, with two-budget confirmation; (3) acquire and audit a broader
verified GM corpus with game-level splits; (4) only pursue larger architectures
where CPU inference budget or GPU training is available.

## 7. Engineering validation

- `make -C native` builds clean (no native source changed in Phase 11).
- Python/native parity on six models (Phase 5, Phase 9 gate, Phase 10 T050,
  T400, shared_draw05, Phase 11 cap32): max abs WDL diff 2.31e-7 at the final
  validation run (`artifacts/phase11/validation_report.json`).
- Search determinism: identical best move and score on repeated 2000-node run.
- UCI smoke with Phase 5 primary/secondary/style weights: exit 0, `readyok`,
  `bestmove g1f3`.
- `python3 -m pytest -q` passes the full repository suite, including Phase 11
  tests for cap32 selection, calibration metrics, GM metrics, arm grouping,
  promotion criteria and margin parsing.

## 8. Promotion decision

`artifacts/phase11/promotion_decision.json` records **`no_promotion`**. No
candidate has a positive 95% CI lower bound at both `nodes12000` and
`movetime100` with 96 games and zero forfeits/overruns. Specifically:

- T=0.5 objective-only: nodes12000 -73.5 [-115.3, -31.7], movetime100 -36.3
  [-93.2, +20.6].
- T=0.75 objective-only: nodes12000 0.0 [-44.9, +44.9], movetime100 -29.0
  [-80.2, +22.2].
- cap32 and margin-control arms: 6000 nodes only, so `missing_confirmation_budget`.
- No candidate satisfies the release criteria; Phase 5 remains official.

## 9. Reproducibility and artifacts

Key modules: `novazero/phase11_audit.py`, `phase11_data.py`,
`phase11_diagnostics.py`, `phase11_gm_eval.py`, `phase11_validation.py`,
`phase11_summary.py`; tests in `tests/test_phase11.py`.
Configurations: `configs/phase11_*.yaml`.
Artifacts: `artifacts/phase11/{audit.json,diagnostics.json,gm_eval.json,validation_report.json,results_summary.json,experiment_registry.json,promotion_decision.json,preservation_report.json}`,
benchmarks/PGNs under `artifacts/phase11/benchmarks/`, logs under
`artifacts/phase11/logs/`, datasets under `artifacts/phase11/datasets/`, models
under `artifacts/phase11/models/`.

Commands used:

```bash
python3 -m novazero.phase11_audit
python3 -m novazero.phase11_data --config configs/phase11_data_cap32.yaml
python3 -m novazero.train --config configs/phase11_train_cap32_draw05.yaml
python3 -m novazero.phase11_diagnostics --config configs/phase11_diagnostics.yaml
python3 -m novazero.phase11_gm_eval --config configs/phase11_gm_eval.yaml \
  --stockfish /tmp/stockfish_src/stockfish/src/stockfish
OMP_NUM_THREADS=1 python3 -m novazero.gauntlet --config configs/<bench>.yaml
python3 -m novazero.phase11_validation
python3 -m novazero.phase11_summary
python3 -m compileall -q novazero
make -C native
python3 -m pytest -q
```

## 10. Open gaps and honest limits

- No GPU was available, so no GPU-scale architecture or training run was done.
- No broad new GM dataset acquisition was performed beyond the existing
  `union_v3`/`v4_test`/`gm_v3_test` assets; the acquisition validation plan is
  documented but not populated with externally downloaded games.
- Stockfish was used only as an evaluation oracle (built in `/tmp` from the
  repository source copy); it is not a training source or component.
- Objective-only arms were run at 6000/12000 nodes and 100 ms; style-on/margin
  controls and cap32 have only 6000-node screens. No candidate has a confirmed
  two-budget improvement.
- GM identity metrics are on frozen test sets and are kept separate from Elo;
  cap32 is a negative result for human move agreement and regret.
- Passing-budget conclusion is limited to the tested Phase 5 opponent, hardware
  and configurations; results are not universal Elo ratings.
