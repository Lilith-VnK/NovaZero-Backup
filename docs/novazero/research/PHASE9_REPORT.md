# NovaZero Phase 9 report — phase-conditioned neural intelligence & search co-design

Date: 2026-12-19. Status: complete, experimental research phase, **no candidate promoted**.
Official release: `release/NovaZero2_GMStyle/` (Phase 5, unchanged).
Machine-readable results: `artifacts/phase9/results_summary.json`,
`artifacts/phase9/promotion_decision.json`.

## 1. Executive summary

Phase 9 tested whether conditioning neural evaluation on a position's material/phase
characteristics (hard material-bucket WDL experts, 2-way phase head, soft gated mixture)
improves playing strength, not just validation accuracy.

**Decision: no_promotion.** Phase 5 remains official; all Phase 9 candidates remain
experimental. The strongest Phase 9 candidate, `p9_gate_draw05` (soft 2-expert gate + the
Phase 7 draw-weighted recipe), passed the 6000-node screen (+58.5 ± 33.7 Elo, 20-72-4,
SPRT accept_h1) and was non-negative at 12000 nodes (+10.9 ± 42.0, SPRT continue) but
**regressed at 100 ms/move: −62.2 ± 54.8 Elo (21-37-38, SPRT accept_h0)** in the clean
rerun, which makes the pre-registered "no regression at 100 ms" check fail. The pooled
confirmation of the two higher-budget 96-game runs is −16.2 ± 33.3 Elo (not positive).
The plain `p9_gate` candidate was negative at every budget (6000 nodes −29.0, 12000 nodes
−88.7, 50 ms −200.6, 100 ms −69.7, 1000 ms −266.9) and lost to the Phase 7 candidate head
to head (−92.6 at 6000 nodes, −181.3 at 100 ms) and to `p9_shared` (−32.7, i.e. the
unconditioned same-recipe control is stronger).

Verified facts:

- All four architectures load natively, agree with the NumPy path to ≤ 1.19e-7 max abs
  WDL error across material boundaries 22/23/44/45/62/63, and repeated searches are
  deterministic. Native build is clean; invalid expert counts are rejected.
- Conditioning did not improve evaluation enough to overcome the cost: `p9_gate` matched
  or slightly beat `p9_shared` on GM validation CE (1.1209 vs 1.1299) and beat it head to
  head at 6000 nodes (+32.7 ± 49.7 Elo), but lost to Phase 5 and to the Phase 7 candidate
  in every matched-game test.
- Calibration, stability, endgame-bucket, latency, and style/identity evidence is
  recorded below and in `artifacts/phase9/neural_investigation.json`,
  `artifacts/phase9/neural_investigation_draw05.json`,
  `artifacts/phase9/evaluator_comparison_draw05.json`,
  `artifacts/phase9/style_continuation.json`.

## 2. Preservation of historical baselines

`artifacts/phase9/preservation/baseline_hashes.json` hashes 15 Phase 5–8 baseline files
(official release weights, Phase 5 release manifest, Phase 6/7/8 model exports and
configs). All 15 match; `phase5_release_present=true` and `phase5_release_unchanged=true`
in `results_summary.json`. No historical Phase 5–8 or earlier Phase 9 artifact was
overwritten:

- Pre-routing-fix `piece4` export/benchmark is archived under
  `artifacts/phase9/models/piece4_pre_routing_fix/` and
  `artifacts/phase9/benchmarks/p9_piece4_pre_routing_fix_nodes6000.*`.
- The first 100 ms `gate_draw05` sample (run before the gauntlet `movetime_ms` alias fix,
  metadata label `1000+0`) is kept as `p9_gate_draw05_movetime100.*`; the clean rerun is
  `p9_gate_draw05_movetime100_clean.*`.
- The first `no_style` ablation (1 forfeit, run under concurrent load) is kept as
  `p9_ablation_no_style.*`; the clean rerun is `p9_ablation_no_style_rerun.*`.

## 3. External research and references consulted

Detailed source table: `docs/novazero/research/SOURCE_REGISTRY.md` (S01–S17).

- Stockfish <https://github.com/official-stockfish/Stockfish> (GPL-3.0) — NNUE feature
  transformer/architecture family, incremental accumulator design, search extensions.
- Lc0 <https://github.com/LeelaChessZero/lc0> (GPL-3.0) — 112-plane input, 1858-move
  policy encoding, PUCT/FPU, neural MCTS.
- nnue-pytorch <https://github.com/official-stockfish/nnue-pytorch> (GPL-3.0) — training
  stack conventions (feature sets, loss weighting, export).
- Maia-2 <https://github.com/CSSLab/maia2> / arXiv:2409.20553 — skill-conditioned human
  move modelling (evaluation reference only in NovaZero).
- Ethereal <https://github.com/AndyGrant/Ethereal> (GPL-3.0), Berserk
  <https://github.com/jhonnold/berserk>, PlentyChess
  <https://github.com/Yoshie2000/PlentyChess>, RubiChess
  <https://github.com/Matthies/RubiChess> (GPL-3.0), ShashChess
  <https://github.com/amchess/ShashChess> (GPL-3.0) — search/NNUE engineering practice
  and expert/conditional-evaluation ideas ("Consilium-style" piece-count experts cited in
  `PHASE9_RESEARCH.md`).
- ChessFENS <https://huggingface.co/datasets/Maxlegrec/ChessFENS> — WDL + 1858-policy
  data schema reference.
- Phase 8 update: `docs/novazero/research/PHASE8_TECHNOLOGY_UPDATE.md`; Phase 9 design:
  `docs/novazero/research/PHASE9_RESEARCH.md`.

No external code, weights, or datasets were copied into NovaZero in Phase 9; the
conditioning rule and native expert heads are original implementations.

## 4. Bugs discovered and root causes

1. **Expert boundary routing mismatch (Python vs native).** Python used
   `np.searchsorted(..., side="right")` while `native/nnue.hpp` used `<=`; positions with
   material exactly 22/44/62 were sent to different experts. Root cause: duplicated
   routing logic in two languages with different tie-break semantics. Fix: single shared
   rule in `novazero/phase_signal.py` (`expert_cut_points`, `expert_id`,
   `expert_array`), used by `novazero/train.py` and `novazero/model_eval.py`; native uses
   the same `<=` rule. `piece4` retrained under the corrected routing: 6000-node screen
   moved from −154.6 ± 48.0 Elo (pre-fix, archived) to −77.2 ± 47.4 Elo.
2. **Hardcoded 4-expert special case in training.** `novazero/train.py` had a
   `model.wdl_experts == 4` branch. Removed; routing is now driven by the model's
   configured `wdl_experts` for any count. Regression tests cover 3, 5, and 8 experts,
   including native/NumPy parity (`test_general_expert_counts_native_numpy_parity`,
   `test_train_supports_general_expert_counts`, `test_expert_routing_supports_general_expert_counts`).
3. **Native declaration-order compile error.** `ev_wdl_from_hidden` was used before its
   declaration in `native/nnue.hpp`. Reordered; `nz_init_wdl_experts` is exported and
   loaded by `novazero/native.py:109`. Native caps experts at `kMaxExperts = 19` and
   returns error code −1 for out-of-range counts.
4. **Model-card loading KeyError.** The model-card builder in `novazero/train.py`
   crashed on Phase 6 union/broadcast manifests and legacy manifests (`KeyError:
   'config'`). Fixed; regression test added in `tests/test_phase6.py`.
5. **UCI `UseStyle` toggle left stale style state.** Setting `UseStyle false` did not
   clear/restore the style evaluator and objective margin. Fixed; regression test in
   `tests/test_phase9.py`. The engine audit now shows style actually changes moves
   (9/24, §8).
6. **Gauntlet `movetime_ms` mode not recognized.** Benchmark configs used
   `mode: movetime_ms`; the gauntlet only recognized `movetime`, so timing-overrun
   accounting was skipped and the label was reported as `1000+0`. Fixed in
   `novazero/gauntlet.py` (`time_control_mode` maps `movetime_ms` -> `movetime`;
   `time_control_label` reports `100ms/move`, `N nodes/move`, `base+inc`) with test
   `test_gauntlet_movetime_ms_alias_and_labels`. The clean 100 ms rerun uses
   `mode: movetime` and reports valid overrun accounting (0 overruns).
7. **Invalid test assumptions in `tests/test_phase9.py`.** Two tests referred to a
   nonexistent `_board_features` helper instead of the public `extract_features_v2` /
   `material_points_from_fen` interface, and
   `test_temperature_scaling_reduces_val_ce` asserted `T > 1` on synthetic logits that
   were underconfident. Temperature scaling only reduces CE when logits are
   overconfident; the test now exercises both overconfident (`T <= 1`) and underconfident
   (`T > 1`) directions through the public `fit_temperature`/`apply_temperature` API.
   No expected value was weakened to force a pass.

## 5. Code and architecture changes

- `novazero/phase_signal.py`: material computation and expert routing shared by training,
  inference and export (`expert_cut_points(n)`: first cuts 22/44/62 for n≥4, evenly spaced
  continuation for higher n; material clamped to last expert above 78).
- `novazero/model.py` / `novazero/train.py`: `wdl_experts`, `gate_hidden` general
  conditioning; `train_policy`; draw-weighted class weights; expert selection via
  `phase_signal`; model-card builder fix; general counts without special cases.
- `novazero/model_eval.py`: NumPy evaluator with expert/gate parity and material from FEN
  board part only.
- `native/nnue.hpp`, `native/api.cpp`, `native/search.hpp`: incremental HalfKP+PSQT
  accumulator, expert WDL heads (`ev_wdl_from_hidden_expert`), soft gate, shared
  `material_expert` rule, `nz_init_wdl_experts`, error handling for invalid counts.
- `novazero/native.py`: loads model export, expert weights/biases and gate MLP; verifies
  model compatibility; exposes `eval_fen`, `search_fen`.
- `novazero/uci.py`: `UseStyle` clears/restores style evaluator and margin; deterministic
  root search; `--second-model` and `--style` support.
- `novazero/gauntlet.py`: time-control alias/labels, matched-game runner with forfeits,
  overruns, SPRT hooks and PGN output.
- `novazero/phase9_eval.py`, `novazero/phase9_investigate.py`,
  `novazero/phase9_style.py`, `novazero/phase9_benchmark_analysis.py`,
  `novazero/phase9_summary.py`: evaluation, calibration/stability, style/identity,
  benchmark post-hoc analysis, and decision artifacts.
- New configs: `configs/phase9_gate_draw05.yaml`,
  `configs/phase9_benchmark_gate_draw05_{nodes6000,nodes12000,vs_phase7_nodes6000,movetime100,movetime100_clean}.yaml`,
  plus ablation configs. New tests in `tests/test_phase9.py`.

## 6. Neural training and evaluation results

Dataset and split: frozen `artifacts/phase6/union_v3` (407,451 train / 18,871 val rows;
v4_train 168,737 + gm_train 238,714; manifest sha256
`572dd04388938f22b40ce3ddcb6196fec101ebfb08efdb613d0ded0aa160343a`). Frozen test sets:
`v4_test` (7,064 positions) and `gm_v3_test` (7,774 positions), never used for tuning.
Training: CPU-only (16 cores, no GPU), seed 202606, 600 steps, H=64/H2=64, sparse HalfKP
(+PSQT) features, AMP requested and `device: auto`; `gate_draw05` used the Phase 7
draw-weighted recipe (`wdl_class_weights [1.0, 0.5, 1.0]`, lr 0.0015, policy weight 1.0)
and took about 53 s. All five Phase 9 candidates used the same seed/data/steps; no frozen
test data was used for training decisions. Final validation (`union_val`) WDL logloss:
shared 1.04095, phase2 1.04128, piece4 1.04369, gate 1.03997, gate_draw05 1.13185
(higher CE is expected for the draw-weighted objective; its draw-prediction rate is
closer to the true draw rate).

Evaluation table (`artifacts/phase9/evaluator_comparison_draw05.json`; latency is a
coarse 3-position NumPy microbenchmark and should be read with ~8% noise, e.g. identical
architectures differ by that much):

| model | params | export bytes | µs/eval | v4 top-1 / CE / ECE | gm top-1 / CE / ECE | gm endgame top-1 / CE | v4 endgame top-1 / CE | experts / gate |
|---|---:|---:|---:|---|---|---|---|---|
| phase5_official | 1,452,384 | 5,819,300 | 0.180 | .5344/.9116/.0349 | .2938/1.3445/.2327 | .254/.1.3649 | .34/1.0567 | 1 / no |
| phase7_h64 | 2,785,664 | 11,152,548 | 0.197 | .5112/.9608/.0217 | .3819/1.1299/.1040 | .470/1.0197 | .18/1.2870 | 1 / no |
| phase7_candidate | 2,785,664 | 11,152,548 | 0.153 | .5467/.9096/.0362 | .3380/1.2840/.2239 | .350/1.2315 | .44/1.1488 | 1 / no |
| p9_shared | 2,785,664 | 11,152,548 | 0.183 | .5112/.9608/.0217 | .3819/1.1299/.1040 | .470/1.0197 | .18/1.2870 | 1 / no |
| p9_phase2 | 2,785,856 | 11,153,828 | 0.147 | .5068/.9620/.0341 | .4030/1.1156/.0613 | .492/1.0079 | .02/1.3683 | 2 / no |
| p9_piece4 | 2,786,240 | 11,156,372 | 0.167 | .5088/.9657/.0656 | .3919/1.1151/.0516 | .510/1.0057 | .04/1.3121 | 4 / no |
| p9_gate | 2,785,856 | 11,154,920 | 0.200 | .5134/.9573/.0319 | .3856/1.1209/.0845 | .449/1.0279 | .18/1.2210 | 2 / yes |
| p9_gate_draw05 | 2,785,856 | 11,154,920 | 0.193 | .5398/.9163/.0481 | .3414/1.2769/.2156 | .329/1.2046 | .40/1.2024 | 2 / yes |

Endgame buckets: `v4_test` has only 50 endgame positions (material ≤22), so its endgame
top-1 is noisy; `gm_v3_test` has 1,315 endgame positions. The endgame expert trained on
`union_v3` receives ≈0.9% of training rows; `p9_phase2` (0.02) and `p9_piece4` (0.04)
collapse on the 50 v4 endgame positions while scoring 0.49–0.51 on the larger GM endgame
bucket, which is the strongest evidence that the small v4 endgame slice is too small to
train an expert on and that endgame data is the binding constraint.

Calibration on `gm_v3_test` (`artifacts/phase9/neural_investigation.json` and
`neural_investigation_draw05.json`; temperature fitted on validation, applied to test):

| model | raw CE | calibrated CE | T | raw ECE@15 | draw pred / true |
|---|---:|---:|---:|---:|---:|
| phase5_official | 1.3445 | 1.1587 | 2.50 (cap) | .2327 | .164 / .438 |
| phase7_candidate | 1.2840 | 1.1220 | 2.50 (cap) | .2239 | .188 / .438 |
| p9_shared | 1.1299 | 1.0924 | 1.90 | .1040 | .292 / .438 |
| p9_phase2 | 1.1156 | 1.0905 | 1.83 | .0613 | .289 / .438 |
| p9_piece4 | 1.1151 | 1.0933 | 2.17 | .0516 | .284 / .438 |
| p9_gate | 1.1209 | 1.0923 | 1.83 | .0845 | .286 / .438 |
| p9_gate_draw05 | 1.2769 | 1.1224 | 2.50 (cap) | .2156 | .183 / .438 |

All models severely under-predict draws on GM positions (true draw rate .438).
Temperature scaling improves every model's CE and ECE but cannot remove the missing draw
mass — a label/objective issue, not a temperature issue. `T` hitting 2.50 for Phase 5,
Phase 7 candidate and `gate_draw05` indicates the search is capped; those models are
underconfident on GM data (or the validation distribution differs), while `p9_shared`/
`p9_phase2`/`p9_piece4`/`p9_gate` are close to calibrated on CE and draw rate (.28–.29
vs .44). `v4_test` ECE is low for all (.022–.066).

Depth/node stability (Spearman ρ between scores at two budgets; mean abs Δcp; big swings
> 300 cp): `p9_piece4` is the most self-consistent (depth 4 vs 8 ρ .93, mean 14 cp; node
200 vs 800 ρ .80, mean 11 cp), `p9_shared`/`p9_phase2`/`p9_gate` are ρ .83–.94 at depths
and .58–.87 across node budgets with zero big swings. `p9_gate_draw05` is less stable
(depth 4 vs 6 ρ .88, mean 35 cp; 4 vs 8 ρ .83, mean 45 cp; node 200 vs 800 ρ .80, mean
42 cp), consistent with its lower CE calibration on GM data. `phase7_candidate` has the
largest node-budget drift (200 vs 800 mean 53 cp, 3.6% big swings). No model shows
systematic score flips; evaluation is not oscillating with depth.

## 7. Playing-strength comparisons

All matches are matched-opening gauntlets against the Phase 5 release
(`release/NovaZero2_GMStyle/`), 96 games each, max 120 plies, no time forfeits
(`forfeits_or_illegal = 0`). Post-hoc SPRT uses bounds ±50 (history: 6000 nodes,
12000 nodes, 100 ms; the 50 ms and 1000 ms runs are descriptive). Elo CI is ±95%.
Positive Elo = NovaZero candidate stronger.

| run | opponent | budget | W / D / L | score | Elo ± CI | SPRT | mean / max ms/move |
|---|---|---|---:|---:|---:|---|---|
| p9_gate_draw05 | Phase 5 | 6000 nodes | 20 / 72 / 4 | .5833 | +58.5 ± 33.7 | accept_h1 (+20.8) | 22.0 / 66.0 |
| p9_gate_draw05 | Phase 5 | 12000 nodes | 19 / 61 / 16 | .5156 | +10.9 ± 42.0 | continue (+2.5) | 35.2 / 88.0 |
| p9_gate_draw05 (clean) | Phase 5 | 100 ms | 21 / 37 / 38 | .4115 | −62.2 ± 54.8 | accept_h0 (−8.1) | 68.7 / 141.2 (0 overruns) |
| p9_gate_draw05 (old sample) | Phase 5 | 100 ms | 21 / 43 / 32 | .4427 | −40.0 ± 51.7 | accept_h0 (−5.8) | 68.1 / 118.7 (metadata invalid) |
| p9_gate_draw05 | phase7_release | 6000 nodes | 19 / 53 / 24 | .4740 | −18.1 ± 46.5 | accept_h0 (−3.3) | 19.7 / 56.8 |
| p9_gate | Phase 5 | 6000 nodes | 12 / 64 / 20 | .4583 | −29.0 ± 40.0 | accept_h0 (−7.3) | 22.0 / 61.5 |
| p9_gate | Phase 5 | 12000 nodes | 14 / 44 / 38 | .3750 | −88.7 ± 51.3 | accept_h0 (−13.0) | 31.7 / 88.2 |
| p9_gate | Phase 5 | 50 ms | 5 / 36 / 55 | .2396 | −200.6 ± 56.7 | accept_h0 (−23.3) | 50.7 / 402.4 |
| p9_gate | Phase 5 | 100 ms | 13 / 51 / 32 | .4010 | −69.7 ± 47.4 | not computed | 185.9 / 594.7 (concurrent load) |
| p9_gate | Phase 5 | 1000 ms | 6 / 22 / 68 | .1771 | −266.9 ± 70.9 | accept_h0 (−23.3) | 646.5 / 1100.9 |
| p9_phase7 (Phase 7 candidate) | Phase 5 | 1000 ms | 25 / 34 / 37 | .4375 | −43.7 ± 56.1 | accept_h0 (−5.4) | 635.1 / 1202.8 |
| p9_h2h_gate_vs_phase7 | Phase 7 candidate | 6000 nodes | 7 / 57 / 32 | .3698 | −92.6 ± 43.4 | accept_h0 (−18.4) | 114.5 / 700.3 |
| p9_h2h_gate_vs_phase7 | Phase 7 candidate | 100 ms | 14 / 22 / 60 | .2604 | −181.3 ± 66.4 | accept_h0 (−17.3) | 65.7 / 115.9 |
| p9_h2h_gate_vs_shared | p9_shared | 6000 nodes | 29 / 47 / 20 | .5469 | +32.7 ± 49.7 | accept_h1 (+5.2) | 23.2 / 82.1 |
| p9_shared | Phase 5 | 6000 nodes | 8 / 64 / 24 | .4167 | −58.5 ± 39.5 | accept_h0 (−14.7) | — |
| p9_phase2 | Phase 5 | 6000 nodes | 8 / 64 / 24 | .4167 | −58.5 ± 39.5 | accept_h0 (−14.7) | — |
| p9_piece4 (routing-fixed) | Phase 5 | 6000 nodes | 12 / 51 / 33 | .3906 | −77.2 ± 47.4 | accept_h0 (−13.2) | — |

Pooled confirmation of `gate_draw05` across its two higher-budget runs (12000 nodes and
clean 100 ms, 192 games) is **−16.2 ± 33.3 Elo**; including both 100 ms samples is about
−23 ± 28 Elo. The early 6000-node result does not generalize; the negative 6000-node
result for `p9_gate` is not overturned by any later budget.

### Component / search co-design ablations

100 ms/move, 64 matched games each, candidate variant vs the `p9_gate` model with one
component changed (positive Elo = variant stronger than `p9_gate`; 0 forfeits unless
noted; clean rerun of `no_style` uses 0 forfeits):

| variant | W / D / L | score | Elo ± CI | SPRT |
|---|---:|---:|---:|---|
| head_off (p9_shared vs gate) | 33 / 17 / 14 | .6484 | +106.3 ± 75.0 | accept_h1 (+7.5) |
| with_policy | 21 / 29 / 14 | .5547 | +38.2 ± 63.0 | accept_h1 (+3.7) |
| no_second | 13 / 41 / 10 | .5234 | +16.3 ± 51.0 | continue (+2.5) |
| with_check_ext | 16 / 30 / 18 | .4844 | −10.9 ± 62.0 | continue (−1.1) |
| no_style (clean rerun) | 15 / 25 / 24 | .4297 | −49.2 ± 66.7 | accept_h0 (−4.3) |
| no_style (old sample, 1 forfeit, archived) | 17 / 36 / 11 | .5469 | +32.7 ± 56.2 | not used |
| no_lmr | 13 / 24 / 27 | .3906 | −77.2 ± 67.9 | accept_h0 (−6.5) |
| no_neural | 1 / 24 / 39 | .2031 | −237.5 ± 68.6 | not computed |

Interpretation: removing the phase-conditioned head (`head_off`, i.e. the same-recipe
shared model) beats `p9_gate` by +106.3 Elo at 100 ms — conditioning is net negative at
this budget. Neural evaluation is the dominant component (no_neural −237.5), policy
ordering helps (+38.2), LMR helps (−77.2 when removed). The clean `no_style` ablation is
negative (−49.2), meaning the style head did not help this candidate at 100 ms in the
clean sample.

## 8. Grandmaster playing identity

`artifacts/phase9/style_continuation.json` (created 2026-12-19):
player-disjoint split of GM-v4 weights; 9,027 test positions, 87 distinct GM identities.

- Policy quality: `gm_v4_style` top-1 .1455, move-type accuracy .6965 (Phase 3 style
  head .1394, .6442). Difference top-1 +0.00609; identity-cluster bootstrap (82
  identities) point +0.00627, 95% CI [−0.00114, +0.01419], fraction of clusters positive
  .439 — the difference includes 0, so no identity improvement is claimed.
- Soundness of top-1 style moves vs the depth-4 Phase 5 best move (cp loss): `gm_v4_style`
  mean loss 57.85 cp, same-as-best .14, accepted within the 40 cp margin .472, guarded
  mean loss 7.34 cp, 0 illegal; played GM moves on the same positions average 39.24 cp
  loss, same-as-best .264 — the style head's raw top-1 is less sound than human GM moves;
  the tactical guard removes most blunders but the raw policy is not GM-accurate. Phase 3
  style head: mean loss 458.1 cp, accepted .454, guarded 6.70 cp, 1 illegal.
- Engine audit after the `UseStyle` fix (24 positions, depth 4): **9/24 moves changed**
  (37.5%), 11 fallback/rejected, 4 no-effect. The style mechanism now affects move
  selection when it has a margin-safe alternative; it is no longer a zero-effect path.
  This is evidence the mechanism operates as designed, not evidence of GM-level identity:
  the raw policy's 57.85 cp average loss and the guarded 7.34 cp average loss show the
  current guard trades identity for safety. Improving identity requires a stronger style
  policy/model and better evaluation of human-like move quality, not loosening the guard.

## 9. Runtime and resources

- Training: CPU-only, 16 logical cores; no GPU available in this workspace. Each 600-step
  candidate train took roughly 50–55 s (gate_draw05 ≈ 52.7 s); models are 2.79 M
  parameters (11.15 MB NumPy export), evaluator-only params 2,785,856 (vs Phase 5
  1,452,384). Data loading from `artifacts/phase6/union_v3` is reused; no additional
  downloads.
- Gauntlet benchmarks: 96 games per run at 6000 nodes took roughly minutes on CPU with
  `OMP_NUM_THREADS=1` per engine process; the 1000 ms/move runs are the longest
  (mean 635–646 ms/move under load). All runs completed in the background job supervisor
  with logs under `artifacts/phase9/logs/`.
- Inference latency (3-position microbenchmark): Phase 5 0.180 µs/eval; `gate_draw05`
  0.193 µs (+7.4%); `p9_gate` 0.200 µs (+11.1%); identical-architecture spread ~8%
  (phase7_h64 0.197 vs p9_shared 0.183), so the latency signal is coarse. Export size
  grew 1.92× over Phase 5 (5.82 MB → 11.15 MB), driven by the wider hidden layer, not
  the expert heads (~390–585 parameters).
- Full-scale GPU training of the conditional architectures was not performed (no GPU in
  this environment; the architecture is tiny enough to have been tested on CPU at the
  frozen 600-step budget). Recommended command for a full run on a GPU host:
  `python3 -m novazero.train --config configs/phase9_gate_draw05.yaml` (config-driven;
  set `device: cuda`, increase `train.max_steps`/epochs and dataset size). This is a
  documented limitation, not evidence for or against conditioning.

## 10. Tests, native build and verification

Run on the final tree (2026-12-19):

- `python3 -m compileall -q novazero tests evals` — exit 0.
- `python3 -m pytest -q tests/test_phase7.py tests/test_phase9.py` — 19 passed.
- `python3 -m pytest -q` — 112 passed (includes `test_phase9.py` general-expert-count
  and parity tests).
- `make -C native -B` — builds clean (`g++ -O3 -march=native -mavx2 -mfma -fopenmp`,
  `-DNZ_FEATS=40961 -DNZ_POLICY=1858`), producing `native/libnovazero.so`.
- Native/NumPy parity across shared, phase2, piece4, gate, gate_draw05 and Phase 5
  models on FENs plus synthetic material 22/23/44/45/62/63/78: worst max abs WDL error
  **1.192e-7** (module self-test 7.15e-7–1.07e-6, within tolerance).
- Determinism: after fresh `load_model`, repeated searches return identical best move,
  depth and nodes for shared, gate and gate_draw05: at `max_depth=4` the repeated pairs
  are shared `(2258, 4, 13789)`, gate `(3010, 4, 48519)`, gate_draw05
  `(2434, 4, 55802)`; also identical at `node_limit=3000` in the earlier check
  (best moves 2258/2258/2434).
- Invalid model handling: a 20-expert export is rejected with
  `RuntimeError: nz_init_wdl_experts failed: -1`; a valid model reloads afterwards with
  `{H:64, H2:64, features:41600, wdl_experts:2, gated:True}`.
- UCI: `python3 -m novazero.uci --model artifacts/phase9/models/shared/model_export.npz
  --second-model release/NovaZero2_GMStyle/weights/nnue_secondary.npz` (and the `gate`
  variant with `--style release/NovaZero2_GMStyle/weights/style_head.npz`) on FEN
  `r1bqk2r/ppppbppp/2n2n2/4p1B1/2B1P3/3P1N2/PPP2PPP/RN1QK2R w KQkq - 3 6`, `go depth 4`:
  both return `bestmove c4f7` in two independent fresh processes, exit 0, empty stderr.
- Preservation: 15/15 baseline hashes match.
- Model export hash (`gate_draw05/model_export.npz`):
  `6d587ea5bcbba0c2d91183accf7e019108df8d451de3611a730edb0156abd524`;
  `native/nnue.hpp`: `942d02eb9913cdc0ea0fd53aad5b3630a8fea35034500f27da259e9bebf3bb99`;
  `native/libnovazero.so`: `bfa052712c626640d2654e1c123d5d5562cbde4d0249a054dbfc50b62e7a258c`.

## 11. Promotion decision

Pre-registered checks (all evaluated on `p9_gate_draw05`; `promotion_decision.json`):

1. 6000-node Elo positive with CI excluding zero — **pass** (+58.5 ± 33.7).
2. No regression at 12000 nodes (point estimate ≥ 0 and not negative) — **pass**
   (+10.9 ± 42.0).
3. No regression at 100 ms/move (clean run) — **fail** (−62.2 ± 54.8).
4. Endgame CE improves on `gm_v3_test` — **pass** (1.3649 → 1.2046); co-primary `v4_test`
   endgame CE regresses on the 50-position slice (1.0567 → 1.2024) and is reported as a
   limitation.
5. Latency penalty under 10% — **pass** on the coarse benchmark (0.180 → 0.193 µs/eval,
   +7.4%; `p9_gate` at +11.1% would fail).
6. Confirmation at 12000 nodes non-negative — **pass**.
7. Confirmation at 100 ms/move non-negative — **fail**.

`pre_registered_checks_all_pass = false`, `decision = no_promotion`, official release
remains `release/NovaZero2_GMStyle/`. No candidate is promoted; none of the Phase 9
models is used by the official release or production serving configuration.

## 12. Unresolved problems and limitations

- Full-scale GPU training of phase-conditioned models was not run; the 600-step CPU
  budget is the same as Phase 7 and may under-train experts (especially endgame).
- Endgame data is the binding constraint: `union_v3` has ≈0.9% endgame rows; the 50-position
  `v4_test` endgame slice is too small for reliable conclusions, and `v4` endgame CE
  regresses.
- The 100 ms commands in older configs (`mode: movetime_ms`) carry invalid timing-label
  metadata and zero overrun accounting; the clean rerun (`p9_gate_draw05_movetime100_clean`)
  is the authoritative 100 ms result. Historical files were preserved, not rewritten.
- The latency microbenchmark is coarse (3 positions; ~8% noise on identical models); a
  proper native throughput benchmark is needed before using latency as a hard gate.
- `p9_gate_draw05`'s 6000-node positive result conflicts with its higher-budget
  regression; any future promotion needs a fresh, larger pre-registered sample at the
  target time control, not post-hoc selection.
- Style identity remains weak: the guarded style head changes moves (9/24) and stays
  tactically safe (7.34 cp mean guarded loss), but its raw top-1 loses 57.85 cp on average
  vs GM moves and the GM-v4 vs Phase 3 identity improvement is not significant. GM-style
  play is not claimed.
- `p9_gate_movetime1000` and `p9_phase7_movetime1000` were run in the background and
  collected; they are descriptive only (n=96, negative for both vs Phase 5 except that
  Phase 7 candidate is less negative).

## 13. Recommended next technical direction

1. **Separate a priori evaluation of conditioning from the draw-weight recipe.** The
   clean `head_off` ablation (+106.3 Elo for shared over gate at 100 ms) says the expert
   head is the main regression source at this budget. Diagnose whether the loss comes
   from hard bucket boundaries, the gate MLP, or from training the shared trunk with
   fewer effective examples per expert; try a single shared trunk with an additive
   material embedding (no separate heads) as a cheaper control before investing more
   experts.
2. **Fix the GM draw distribution.** The dominant calibration failure is under-predicted
   draws (.18–.29 vs .44 true on GM positions) with temperature hitting the 2.50 cap.
   Add draw-aware training data/labels at GM time controls and a proper 50-move-rule /
   repetition-aware label policy rather than tuning temperature on the frozen test set.
3. **Collect endgame data** (material ≤ 22) and/or upweight the existing endgame bucket
   before testing endgame experts; 0.9% of training rows cannot train a specialist.
4. **Run the full GPU training config** (`configs/phase9_gate_draw05.yaml` with
   `device: cuda`, larger step budget) only after (1)–(3), and pre-register the promotion
   sample at 100 ms and 1000 ms with a larger game count to tighten CIs (currently
   ±54.8 Elo at 100 ms).
5. **Style:** train the style policy on more GM positions with a move-quality filter and
   evaluate identity separately from strength with the cluster-bootstrap protocol; do
   not loosen the 40 cp guard.
