# NovaZero — Build Plan

## Goal and users

Build NovaZero, a chess intelligence system whose current release is `NovaZero2_GMStyle` (Phase 5; supersedes `NovaZero1_GMStyle`): a strong neural chess engine that also makes adaptive, coherent, human-like GM decisions. Users are the NovaZero research team (and anyone who runs the engine). "Working" means: an executable engine that plays legal, verified chess; a reproducible, config-driven training and evaluation pipeline whose numbers are written from real runs; and a research record that separates documented facts from hypotheses.

## Scope

In scope (Phase 1): research charter and technology inventory; own legal move generator verified with perft; classical alpha-beta (PVS + quiescence + TT + ordering) baseline; config-driven PyTorch training of a WDL + policy evaluator on a real dataset with a leak-free, frozen evaluation split; evaluation harness (move-match, WDL loss/calibration, fixed-depth head-to-head match with Elo estimate); smoke run that writes metrics to a file; unit and perft tests.

Out of scope for now: UCI protocol polish, C++/Rust rewrite, distributed training, external engine gauntlets, final `NovaZero1_GMStyle` release naming.

## Architecture

- **Language/stack**: Python 3.11 for research speed; PyTorch (CPU here) for the evaluator; numpy/pyarrow for data. A native (C++/Rust) movegen + incremental accumulator is deferred until the Python pipeline proves the design (Phase 2) - measurable reason: perft/search throughput.
- **Board/support**: `novazero/board.py` (board, FEN, legal moves, make/unmake, perft). `python-chess` is used only for dataset parsing and for cross-checking perft, never inside the engine's hot path.
- **Engine**: `novazero/eval_classical.py` (material + piece-square + mobility + king safety baseline), `novazero/search.py` (negamax PVS, iterative deepening, quiescence, TT, MVV-LVA/killer/history ordering, null-move), `novazero/engine.py` (play a move, run a match).
- **Neural evaluator**: `novazero/features.py` (mirrored piece-square sparse features, Lc0-style 1858 move index), `novazero/model.py` (PyTorch embedding-bag feature transformer -> MLP with WDL and policy heads), `novazero/model_eval.py` (inference adapter for search).
- **Training**: `novazero/train.py` + YAML configs in `configs/`. Seeded, checkpointed, mixed precision when a GPU exists, metrics to JSONL + JSON summary. Data split is by source game/position-block id: train / val / frozen test, with a position-overlap leakage check.
- **Evaluation**: `novazero/evaluate.py` (top-1 move match, WDL log-loss/Brier/calibration, head-to-head match at fixed depth with colours swapped, Elo estimate).
- **Data**: real positions from Hugging Face `Maxlegrec/ChessFENS` (Lichess/Leela-derived WDL + 1858-policy rows), pinned by dataset revision and row slice; a small local slice is committed only as a manifest (path, revision, row range, SHA-256), not as fake data.
- **Secrets**: none required; `HF_TOKEN` via Vault only if a gated dataset is ever used.
- **Deliverables**: code under `novazero/`, configs under `configs/`, tests under `tests/`, research docs under `docs/novazero/research/`, run outputs under `artifacts/`.

## Risks and assumptions

- No GPU here: training is a smoke-scale demonstration on CPU; full-run command and A100-class hardware are specified in configs and reports.
- Real GM games from pgnmentor.com are blocked by the workspace egress policy (403); data comes from Hugging Face instead.
- Lc0-style policy labels are strong-engine preferences, not measured human moves; "human-like" claims require dedicated human-move data and will be validated in a later phase, not assumed.
- Python search is ~100x slower than Stockfish; strength claims are only made relative to the local baseline at equal depth/nodes.

## Phases

## Phase 1: Research foundation, verified engine core, baseline and smoke-trained evaluator
Goal: a perft-verified legal move engine, a classical baseline, and a config-driven neural evaluator pipeline that trains on real data and is compared against the baseline on a frozen split.

- [x] Research docs under `docs/novazero/research/` (9 documents + `SOURCE_REGISTRY.md`) built from inspected repositories, papers and documentation with facts separated from hypotheses.
- [x] `novazero/board.py` passes the perft suite (startpos, Kiwipete, positions 3-6); tests cross-check legal moves and FEN against `python-chess`.
- [x] Classical baseline evaluator + alpha-beta PVS search with quiescence, TT and move ordering; deterministic best-move and match harness.
- [x] Config-driven PyTorch training (`configs/smoke.yaml`, `configs/full.yaml`, `configs/smoke_wdl_only.yaml`): half-king sparse features, WDL + policy heads, seed, checkpointing, AMP flag, metrics logged to JSONL/JSON; leak-free train/val/test split from real data with a manifest and SHA-256.
- [x] Smoke run on a CPU subset completes and writes metrics to `artifacts/smoke/metrics.json`; evaluation reports baseline vs trained evaluator metrics, ablations and a fixed-depth head-to-head match with Elo estimate (`eval.json`, `ablation.json`, `match.json`).
- [x] Tests (`pytest`) cover movegen/perft, search equivalence and legality, features/policy indexing, node limits, and the training/eval entry points.

Acceptance: `pytest` passes; the smoke run writes `artifacts/smoke/metrics.json` and `eval.json` with real numbers; research docs exist and every material external claim cites a registered source.

## Phase 2: Native NNUE evaluator and self-play reinforcement learning
Goal: move the hot path to a native incremental evaluator and add the self-play training loop.

- [x] C++ or Rust movegen + incremental feature accumulator with SIMD; parity test against the Python engine perft and eval.
- [x] Self-play generator with MCTS/PUCT (Dirichlet noise, temperature schedule) using the trained evaluator.
- [x] RL loop (policy + value targets from search, replay buffer, checkpoint promotion gated on frozen-eval metrics).
- [x] Throughput benchmark report (nodes/s Python vs native, latency per eval).

Acceptance: native engine passes the same perft suite, beats the Phase 1 engine in a fixed-time match, and a self-play cycle improves frozen-eval loss.

## Phase 3: Hybrid search and adaptive GM-style decision layer
Goal: determine by ablation which search/evaluation hybrids actually add strength, and train the style-conditioned policy.

- [x] Neural policy move ordering and candidate pruning inside alpha-beta; Gumbel/PUCT hybrid experiment.
- [x] Uncertainty-aware evaluation (WDL entropy / ensemble disagreement) driving depth allocation and verification.
- [x] Style/condition heads (position-type classifier, human-GM move distribution from human game data) with risk-aware move selection that never weakens objective play below a configured margin.
- [x] Ablation matrix: each component on/off, strength + latency + style metrics.

Phase 3 report: `docs/novazero/research/PHASE3_HYBRID_GM_LAYER.md`; artifacts under
`artifacts/phase3/`; tests in `tests/test_phase3_hybrid.py`.

Acceptance: every retained component shows a measured gain or a justified trade-off in the ablation report; simpler architecture remains eligible to win.

## Phase 4: Strength and identity validation, release `NovaZero1_GMStyle`
Goal: independently demonstrated strength and a recognizable adaptive GM identity.

- [x] External gauntlet against Stockfish levels / Lc0 at fixed time controls with SPRT and colour-swapped openings.
- [x] Human-likeness evaluation (move agreement with GM choices by position phase, style consistency, no self-harm metric).
- [x] Sealed test set opened once; model cards, checkpoint hashes, license audit, reproducibility manifest.
- [x] Release build named `NovaZero1_GMStyle` with UCI interface and documentation.

Phase 4 report: `docs/novazero/research/PHASE4_RELEASE_VALIDATION.md`; pre-registration
`docs/novazero/research/PHASE4_PREREGISTRATION.md`; release `release/NovaZero1_GMStyle/`;
artifacts under `artifacts/phase4/`; tests in `tests/test_phase4_release.py`.

Acceptance: sealed-test results and external match report meet the pre-registered thresholds published before the sealed test was opened; release artefacts reproduce from the manifest. (16/16 sealed thresholds passed; gauntlet integrity checks passed and SPRT honestly accepted H0 — the engine is weaker than low-level Stockfish at 50 ms/move.)

## Phase 5: Neural strength recovery and engine intelligence, release `NovaZero2_GMStyle`
Goal: demonstrate measurable playing-strength improvement over `NovaZero1_GMStyle` with a rebuilt data foundation, corrected neural evaluation and evidence-based search settings.

- [x] Forensic diagnosis: reproduce Phase 4 gauntlet, audit feature layout, WDL calibration, search components and UCI/termination integrity.
- [x] Rebuild training data on verified CC0 Lichess games with hash-pinned manifests, deduplication, player/position-disjoint splits and zero leakage.
- [x] Reconstruct neural evaluation: fix HalfKP v2 layout (41601 rows, PSQT block), retrain H=32/64/96 and WDL-only variants, evaluate on frozen test and sealed human set, calibrate WDL temperature, select primary/secondary.
- [x] Apply search-ablation findings to defaults (disable check-extension, keep LMR) and verify native/Python parity and determinism.
- [x] Human-likeness evaluation and playing-strength gauntlet (Stockfish Elo 1320, Skill 0, and Phase 4 release).
- [x] Build and verify release `NovaZero2_GMStyle` with UCI launcher, weights, model card, license audit, hashes and reproduce manifest.

Phase 5 report: `docs/novazero/research/PHASE5_NEURAL_RECOVERY.md`; release `release/NovaZero2_GMStyle/`; regression gate `evals/run_engine_eval.py` (60 cases in `evals/phase5_engine_eval.jsonl`);
artifacts under `artifacts/phase5/`; tests in `tests/test_phase5.py`.

Acceptance: measurable improvement over Phase 4 on frozen/sealed evaluation, human-likeness and head-to-head play; gauntlet integrity checks pass and results are reported honestly. (Objective policy top-1 0.145 → 0.226, sealed 0.147 → 0.212, WDL CE 1.2655 → 0.9116 calibrated; head-to-head 9/3/0 vs Phase 4; still weaker than Stockfish Elo 1320 and Skill 0 at 50 ms/move — SPRT accept_h0.)

## Phase 6: Neural training, GM data recovery and strength validation

Goal: continue from Phase 5 without treating Phase 5 as proof of Grandmaster strength; preserve the Phase 5 release as the official baseline and promote only reproducible, measurable gains.

- [x] Preserve `release/NovaZero2_GMStyle/`, Phase 5 data/models/logs, and `artifacts/phase5/v4/ablations/`; re-analyse Phase 5 gauntlet weaknesses.
- [x] Audit `novazero/board.py` and `evals/run_engine_eval.py` (general UCI parsing/castling; no fixture special cases); fix legacy v1 style/NNUE evaluator out-of-range feature crash by matching training's mask and add regression test.
- [x] Validate `configs/phase5_train_gpu.yaml` (data/split provenance, init, checkpoint recovery, seed, AMP request, logging) and run it on CPU (`artifacts/phase6/gpu_full_train.log`); full GPU run not executed (no GPU).
- [x] Recover verified GM-vs-GM data from Lichess Broadcasts (CC-BY-SA-4.0, revision pinned): `gm_broadcast_v2` (2,253 games / 93,507 positions) and `gm_broadcast_v3` (6,455 selected, 3,451 split games / 261,921 positions), with title/FIDE/event/date/time-control metadata, purpose masks, player-disjoint splits and zero leakage; build leakage-clean union `union_v3` (407,451 train / 18,871 val).
- [x] Train and compare WDL/policy models (GM-only and union, H32/64/128, joint vs WDL-only, seed variance), calibrate temperatures on val, evaluate on frozen test sets; train and evaluate GM style heads.
- [x] Controlled search/neural ablation (WDL, policy, search-guided policy, LMR, check-extension, neural integration): keep Phase 5 defaults; no option beat baseline.
- [x] Select candidate (union_h64) and benchmark vs Phase 5 at 6000/12000 nodes and 50/100 ms/move plus Stockfish anchors, with matched openings/colours, Elo CI, post-hoc SPRT and weakness categories.
- [x] Promotion decision: Phase 5 release remains official; union_h64 and GM-v3 style retained as experimental; no release promotion.

Phase 6 report: `docs/novazero/research/PHASE6_REPORT.md`; decision `artifacts/phase6/promotion_decision.json`; recorded metrics `artifacts/phase6/results_summary.json`; artifacts under `artifacts/phase6/`; tests in `tests/test_phase6.py`.

Acceptance: Phase 5 preserved; GM data provenance and zero leakage verified; neural comparisons on frozen tests; controlled ablations; multi-time-control benchmark with CI/SPRT and weakness categories; honest decision (no strength promotion — 6000 nodes +88.7 ± 58.6 accept_h1, 12000 nodes -36.3 ± 58.2 accept_h0, 50/100 ms -21.7/-36.3 Elo; WDL top-1 gate failed at 0.433; still much weaker than Stockfish anchors). Full GPU training remains open.

## Phase 7: Neural recovery, search interaction and Grandmaster data development

Goal: diagnose and fix the Phase 6 WDL regression and inconsistent playing-strength results without growing the model; keep the Phase 5 release official and treat every Phase 7 candidate as experimental until proven.

- [x] Preserve `release/NovaZero2_GMStyle/` and all Phase 5/6 checkpoints, datasets, logs and ablations; register provenance in `artifacts/phase7/registry.json`.
- [x] Diagnose the WDL regression (labels, class balance, train/val shift, features, loss weighting, LR/checkpoint convergence, calibration/Brier/ECE, Phase 5 vs 6 pipeline delta): broadcast-heavy union data shifts predictions toward draws; WDL head overfits early; recalibration alone does not recover top-1 (`artifacts/phase7/wdl_diagnosis.json`).
- [x] Controlled recovery experiments (draw class weight, domain weighting, policy weight, Phase 5 recipe, temperature calibration) on frozen eval sets: `union_h64_selwdl_draw05` recovers eval60 top-1 to 0.500 (gate 0.45 met, Phase 5 0.567) and v4 test CE 0.9117 -> 0.9107 (`artifacts/phase7/experiment_eval.json`).
- [x] Search-neural interaction: score/move stability across node budgets and depths, search-option ablations, and explanation of the Phase 6 6k-vs-12k discrepancy (unmatched samples); Phase 5 search defaults unchanged (`artifacts/phase7/search_neural.json`).
- [x] GM data recovery GM-v4 from Lichess Broadcasts (CC-BY-SA-4.0, revision-pinned): 3,719 games / 288,929 positions, metadata and purpose masks, 0 player/FIDE/game/FEN leakage across splits (`artifacts/phase7/gm_broadcast_v4/`, `artifacts/phase7/gm_dataset_audit_v4.json`).
- [x] GM-style evaluation on frozen 7,774-position slices with search soundness probe; style heads stay experimental (`artifacts/phase7/style_report.json`).
- [x] Benchmark `union_h64_selwdl_draw05` vs Phase 5 release at 6000/12000 nodes and 50/100 ms/move (96 matched games each), with post-hoc SPRT and weakness categories; assemble registry/summary and record the promotion decision.

Phase 7 report: `docs/novazero/research/PHASE7_REPORT.md`; decision `artifacts/phase7/promotion_decision.json`; summary `artifacts/phase7/results_summary.json`; registry `artifacts/phase7/experiment_registry.json`; tests in `tests/test_phase7.py`.

Acceptance: Phase 5 preserved; WDL regression root-caused with corrective experiments; search interaction measured; GM-v4 built and audited with zero leakage; honest promotion decision (no release promotion — candidate passes the 0.45 gate at 0.500 but trails Phase 5 0.567 on eval60; vs Phase 5: 6000 nodes +58.5 ± 44.6 accept_h1, 12000 nodes +32.7 ± 41.8 accept_h1, 50 ms +25.4 ± 49.7 accept_h1, 100 ms +7.2 ± 52.1 continue, pooled 0.5443 over 384 games, 0 forfeits/overruns; still far from GM strength). Training on GM-v4 and full GPU training remain open.

## Phase 8: Consistent strength validation & component-level optimization

Goal: resolve the inconclusive Phase 7 100 ms result, attribute strength to components, and make an evidence-based promotion decision. Phase 5 stays official throughout.

- [x] Preserve Phase 5 release, Phase 6/7 checkpoints, datasets, configs, logs, benchmark results and promotion decisions (`artifacts/phase8/results_summary.json` → `preserved` all true).
- [x] UCI switches `UseLmr` / `CheckExtension` and repeatable `--opt NAME=VALUE` in `novazero/uci.py` (needed for honest search ablations; smoke-tested).
- [x] Resolve the 100 ms/move question: 160 more matched games (same openings pool) + Phase 7's 96 = 256 games, combined 74/109/73, score 0.502, +1.4 Elo (CI ≈ [−41, +44]), SPRT continue even at ±50 bounds → the Phase 7 edge does not generalize to longer budgets (`artifacts/phase8/benchmarks/p8_movetime100_continuation.{json,pgn}`).
- [x] Component ablations, 6 × 64 matched games at 100 ms/move (`configs/phase8_ablation_*.yaml`, `artifacts/phase8/ablations/`): neural evaluator dominates (−325.9 ± 81.6 without it); style/second-model/LMR removal each cost ~20–40 Elo (CIs include 0); policy ordering +27 ± 68; check extensions −5 ± 70.
- [x] Neural investigation (`novazero/phase8_neural.py`, `configs/phase8_neural.yaml`, `artifacts/phase8/neural_investigation.json`): candidate better on v4_test (0.547 vs 0.534) and gm_v3_test (0.338 vs 0.294), worse on eval60 (0.500 vs 0.567); calibration fine (ECE15 ≤ 0.088); top1-vs-Elo Spearman rho = 0.5 over 9 points from 2 models — descriptive, not causal.
- [x] GM-v4 style experiment on CPU (`configs/phase8_style_gm_v4_data.yaml`, `configs/phase8_style_gm_v4.yaml`, `configs/phase8_style.yaml`): 267,630/12,272/9,027 positions; test type acc 0.696; independent eval `artifacts/phase8/style_report.json` — GM-v4 matches GM-v3 (top-1 0.145), no GM-style-learning claim made, nothing promoted.
- [x] Technology update: `docs/novazero/research/PHASE8_TECHNOLOGY_UPDATE.md` (MoE NNUE proven elsewhere; phase-conditioned head is the next candidate; adoption stays ablation-first).
- [x] Promotion decision: **not promoted** (`artifacts/phase8/promotion_decision.json`); report `docs/novazero/research/PHASE8_REPORT.md`; summary `artifacts/phase8/results_summary.json`.

Acceptance: Phase 5 preserved and official; 100 ms question resolved with 256 games; component contributions measured with matched-game CIs; neural findings reported with calibration and phase slices; GM-v4 evaluated independently with soundness probe and no overclaim; all decisions evidence-based and reproducible (config + PGN + JSON + log per match).

Open: GPU-scale training (union_v3 + GM-v4, phase-conditioned head); larger ablation samples (64-game CIs ±60 Elo except no_neural); longer budgets (≥ 1 s/move).

## Phase 9: Phase-conditioned neural intelligence & search co-design

Goal: test whether phase-conditioned evaluation (material-derived experts, soft gating) improves playing strength. Phase 5 stays official throughout; all Phase 5–8 artifacts preserved (15 baseline files hashed, `artifacts/phase9/preservation/baseline_hashes.json`, verified intact at every summary regeneration).

- [x] Research doc `docs/novazero/research/PHASE9_RESEARCH.md`: conditioning signals (material ≤22 = endgame, cuts 22/44/62), five architecture candidates, pre-registered promotion rule.
- [x] Implementation: `novazero/phase_signal.py` (shared routing, `expert_cut_points`/`expert_id`, general expert counts), expert WDL heads (hard 2/4-expert + soft gated) in `novazero/model.py`/`novazero/train.py`, native expert evaluation in `native/nnue.hpp` (`ev_wdl_from_hidden_expert`, `nz_init_wdl_experts`), wired through `native/search.hpp`/`api.cpp` and `novazero/native.py`. `make -C native -B` builds clean; Python/native WDL parity max error 1.192e-7 across shared/phase2/piece4/gate/gate_draw05 and material 22/23/44/45/62/63; repeated searches deterministic; invalid 20-expert export rejected.
- [x] Routing boundary fix: Python and native share the ≤ rule for material exactly at a cut; `train.py` hardcoded 4-expert branch removed (general counts tested for 3/5/8 experts); `piece4` retrained after the fix (old export archived as `piece4_pre_routing_fix`; screen moved −154.6 → −77.2 Elo). Model-card KeyError fixed; UCI `UseStyle` now clears/restores style state (style audit changes 9/24 moves).
- [x] Gauntlet `movetime_ms` alias fixed (`movetime_ms` → `movetime`, labels `Nms/move`/`N nodes/move`); clean 100 ms rerun uses `mode: movetime` and records valid overruns (0) while keeping the old sample archived.
- [x] Models trained (CPU, 16 cores, seed 202606, frozen `union_v3` 407,451 train / 18,871 val): `p9_shared`, `p9_phase2`, `p9_piece4`, `p9_gate`, `p9_gate_draw05` (Phase 7 draw-weighted recipe, ≈53 s) in `artifacts/phase9/models/`; all load natively and produce valid WDL/CP/legal moves.
- [x] Neural investigation (`neural_investigation.json`, `neural_investigation_draw05.json`, `evaluator_comparison_draw05.json`): all models under-predict GM draws (.16–.29 vs .44 true; T hits cap 2.50 for Phase 5/Phase 7 candidate/gate_draw05); endgame expert collapse on the 50-position v4 slice (top-1 .02–.04 for phase2/piece4; .45–.51 on 1,315 GM endgame positions; union_v3 ≈0.9 % endgame); stability ρ .83–.94 at depths, .58–.87 across node budgets, zero >300 cp swings except phase7 candidate (3.6 % at 200 vs 800 nodes).
- [x] GM identity continuation `artifacts/phase9/style_continuation.json`: GM-v4 vs Phase 3 top-1 diff +0.006 (identity-cluster CI [−0.001, +0.014] includes 0); style top-1 mean loss 57.85 cp vs depth-4 Phase 5 best (guarded 7.34 cp, 0 illegal); guarded engine audit after `UseStyle` fix changes 9/24 moves — mechanism active, no improved GM-style play claimed.
- [x] Matched-game benchmarks vs Phase 5 (96 games each, `artifacts/phase9/benchmarks/` + PGNs, 0 forfeits): shared −58.5 ± 39.5, phase2 −58.5 ± 39.5, piece4 −77.2 ± 47.4 (6000 nodes); gate −29.0 ± 40.0 (6000), −88.7 ± 51.3 (12000), −200.6 ± 56.7 (50 ms), −69.7 ± 47.4 (100 ms, run under load), −266.9 ± 70.9 (1000 ms); Phase 7 candidate −43.7 ± 56.1 (1000 ms); gate vs Phase 7 candidate −92.6 ± 43.4 (6000 nodes), −181.3 ± 66.4 (100 ms); gate vs shared +32.7 ± 49.7.
- [x] Best candidate `p9_gate_draw05`: 6000 nodes +58.5 ± 33.7 (20-72-4, SPRT accept_h1), 12000 nodes +10.9 ± 42.0 (19-61-16, SPRT continue), clean 100 ms −62.2 ± 54.8 (21-37-38, SPRT accept_h0, 0 overruns); vs Phase 7 candidate 6000 nodes −18.1 ± 46.5; pooled 12000+100 ms −16.2 ± 33.3.
- [x] Ablations vs gate at 100 ms (64 games each, clean rerun values): head_off +106.3 ± 75.0 (unconditioned control beats gate), with_policy +38.2 ± 63.0, no_second +16.3 ± 51.0, with_check_ext −10.9 ± 62.0, no_style_rerun −49.2 ± 66.7 (old no_style sample archived), no_lmr −77.2 ± 67.9, no_neural −237.5 ± 68.6.
- [x] Promotion decision: **no_promotion** (`artifacts/phase9/promotion_decision.json`; `pre_registered_checks_all_pass=false`, failing check `no_regression_100ms`; full criteria in `docs/novazero/research/PHASE9_REPORT.md` §11). Phase 5 (`release/NovaZero2_GMStyle/`) remains official; Phase 9 candidates remain experimental.
- [x] Deliverables: `artifacts/phase9/results_summary.json`, `artifacts/phase9/promotion_decision.json`, `docs/novazero/research/PHASE9_REPORT.md`; 15/15 baseline hashes match; tests `python3 -m pytest -q` 112 passed, `python3 -m pytest -q tests/test_phase7.py tests/test_phase9.py` 19 passed; `python3 -m compileall -q novazero tests evals` clean; UCI shared/gate both return `bestmove c4f7` at depth 4.

Acceptance: Phase 5 preserved and official; diagnosis before architecture; conditioning tested honestly across four expert configurations with matched-game evidence; weak bucket-level results reported, not hidden; negative result documented with calibration, stability, and latency evidence; no silent promotion.

Open: GPU-scale training of conditional architectures (command: `python3 -m novazero.train --config configs/phase9_gate_draw05.yaml` on a CUDA host); endgame data acquisition (the ≈0.9 % endgame share is the binding data limitation; v4 endgame CE regresses 1.0567 → 1.2024 on 50 positions); larger pre-registered 100 ms/1000 ms confirmation sample before any future promotion (CIs ±54.8 Elo at 100 ms); proper native throughput benchmark (latency microbenchmark noisy ~8 %); historical `movetime_ms` configs retain invalid timing-label metadata (clean rerun is authoritative).

## Phase 10: Architecture evolution & Grandmaster-level intelligence development

Goal: test whether evaluation-scale repair, conditional/gated computation, draw weighting or a different architecture produces a reproducible strength gain over Phase 5, and assess the Grandmaster-identity objective separately. Phase 5 (`release/NovaZero2_GMStyle/`) stays official throughout.

- [x] Preserve Phase 5–9 artifacts: 16 frozen files hashed in `artifacts/phase10/preservation/baseline_hashes.json`, all match; Phase 9 15-file set still matches (`python3 -m novazero.phase10_summary`).
- [x] Postmortem audit (`novazero/phase10_audit.py` → `artifacts/phase10/audit.json`): corrected `union_v3` endgame share to ~9.1 % (0.9 % was `data_gm_v4`), identified raw-vs-calibrated export confound, no split leakage.
- [x] E10-1 calibration (`novazero/phase10_calibration.py`, `configs/phase10_calibrate.yaml`, `artifacts/phase10/calibration.json`): temperature fitting improves GM CE/ECE but lowers 6000-node score in all three pairs (gate_draw05 −43.7 ± 37.1, phase7 −0.0 ± 40.1, shared −73.5 ± 41.8).
- [x] E10-2 WDL-temperature dose-response (`artifacts/phase10/preregistration.json`, 96 matched games each): T=0.5 +88.7 ± 38.6, T=0.75 +88.7 ± 49.0, T=1.0 raw +58.5 ± 33.7, T=2.51 −43.7 ± 37.1, T=4.0 −43.7 ± 42.3 at 6000 nodes.
- [x] E10-3 factorial (`artifacts/phase10/preregistration_e10_3.json`, `configs/phase10_shared_draw05.yaml`): `shared_draw05` scores +58.5 ± 44.6 (28-56-12) vs Phase 5 at 6000 nodes, matching gated+draw (+58.5); draw weighting, not gating, drives the Phase 9 screen gain.
- [x] E10-4 confirmation (`artifacts/phase10/preregistration_e10_4.json`, `configs/phase10_confirm_{T050,T075}_{nodes12000,movetime100}.yaml`, 96 matched games per cell, 0 overruns/forfeits): T=0.5 +10.9 ± 34.0 at 12000 nodes, −58.5 ± 53.3 at 100 ms; T=0.75 +29.0 ± 40.0 and −10.9 ± 53.6. No positive CI lower bound at either budget.
- [x] Dataset structure audit (`novazero/phase10_data_audit.py` → `artifacts/phase10/dataset_structure.json`): `union_v3` train 97.5 % consecutive-ply rows, 0.25 % global placement duplicates; `gm_broadcast_v4` 98.1 % adjacent.
- [x] Research docs `docs/novazero/research/phase10/` (10 files) and Phase 10 report `docs/novazero/research/PHASE10_REPORT.md`; summary `artifacts/phase10/results_summary.json`; registry `artifacts/phase10/experiment_registry.json`; decision `artifacts/phase10/promotion_decision.json` (**no_promotion**).
- [x] Final-tree checks: `python3 -m pytest -q` 118 passed; `python3 -m compileall -q novazero evals` clean; `make -C native clean && make -C native` clean; NumPy/native parity and deterministic UCI re-search confirmed on shared_draw05, T050, T075 and Phase 5.

Acceptance: Phase 5 preserved and official; scale and architecture hypotheses tested with pre-registered screens and confirmation; honest no_promotion decision; all decisions backed by artifacts on disk.

Open: GPU-scale training (`python3 -m novazero.train --config configs/phase10_shared_draw05.yaml` on CUDA); Lc0/Maia-1 build blocked by proxy 403 on `wrapdb.mesonbuild.com`; GM-strength and GM-identity targets remain unmet.
