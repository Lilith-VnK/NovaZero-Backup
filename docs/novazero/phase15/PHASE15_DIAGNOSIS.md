# NovaZero Phase 15 — Forensic Diagnosis of Phase 13 and Phase 14

Status: diagnosis complete (2026-12-22). All evidence files live under `artifacts/phase15/audit/` and
`artifacts/phase15/diagnosis/` and are produced by:
`python3 -m experimental.phase15.tools.audit_baselines` and
`python3 -m experimental.phase15.tools.diagnose_phase14` / `analyze_games`.

## 0. Baseline audit (immutable assets verified)

`artifacts/phase15/audit/baseline_audit.json`, all 5 checks pass:

| asset | sha256 | check |
|---|---|---|
| Phase 13 stable model `release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13` | `bdcf16b4…d600f4` | matches the mandated SHA256 |
| frozen benchmark `artifacts/phase14/benchmarks/tactical_endgame_v1.json` | `1a9d1fbb…` | matches Phase 14 decision record |
| `artifacts/phase14/datasets/sf12_wdl/train.npz` (734,709 rows) | `5e63e8e7…` | clean post-fix dataset |
| `artifacts/phase14/datasets/frozen_deep/val.npz` (18,871 rows) | `c9dae1cc…` | clean post-fix dataset |
| `release/stable_release.json` | — | names `NovaZero3_GMStyle` as official stable |

11 Phase 13/14 model checkpoints and 7 datasets were hashed and recorded. No historical file was
modified; Phase 15 writes only under `artifacts/phase15/` and `reports/phase15/`.

## A. Neural network diagnosis

### A.1 What Phase 13/14 actually are

- Architecture (`novazero` hybrid): `1728 → 128 → 32 → 1`, 225,473 params, ReLU, output × 100 cp.
- Inputs: 2 × (12 piece-square slots × 64 squares) + 2 × (8 king buckets × 12) features, perspective =
  side to move. Each position has ~52 active features (`diagnosis/data_stats.json`).
- White and black perspectives occupy **disjoint** embedding rows (`persp * 768`, `persp * 96` in
  `experimental/phase14/engine/nnue.hpp` `hybrid_base_feature` / `hybrid_king_feature`). Eval uses only
  `acc[ply][pos.side]`.
- Training data: 734,709 unique FENs labeled by Stockfish 19 depth 12 (cp clipped ±2000 + WDL), 34.6%
  endgame / 45.4% middlegame / 20.0% opening. Frozen val/test are depth 14. Train∩test overlap = 0 for
  all three test sets. WDL targets: mean (win 0.244, draw 0.552, loss 0.204), 88.6% confident (>0.8).

### A.2 Measured weaknesses and root causes

1. **Training schedule truncated while still improving (high confidence).**
   Every Phase 14 hybrid candidate (`clean_exp_hyb_h128_sf12`, `..._wdl`, `exp_hyb_h128_sf12`) peaked at
   the final epoch 12/12 of a cosine schedule; `hyb2` peaked at epoch 2 and overfit. Phase 14 therefore
   compared a *converged-early* `hyb2` against an *unconverged* `hyb`, and shipped an undertrained E1.
   Supporting evidence: `artifacts/phase14/models_clean/*/metrics.jsonl` and `model_card.json`.
2. **No weight sharing between colours; no horizontal mirroring (high confidence for waste, medium
   for impact).** The 1728 inputs encode white and black perspectives separately and treat files e–h
   asymmetrically vs a–d. Train rows are balanced (366,828 white-to-move vs 367,881 black-to-move), so
   each disjoint half of the embedding sees only half the data. Standard modern NNUEs share one weight
   table between colours and mirror the board by own-king file (`HalfKAv2_hm`, see PHASE15_RESEARCH.md).
   Phase 14's `hyb2` (king-bucket × piece-square, 14,016 inputs, 1.8M params) was a different, much
   larger step that overfit, not a test of sharing/mirroring.
3. **Dead second-layer capacity and compressed predictions (medium confidence).**
   On val, clean E1 has 18.8% dead `h2` neurons (6/32 never active), vs 9.4% for Phase 13 stable;
   calibration slope 0.95 (predictions compressed toward 0). `hyb_h128_sf12_wdl` has 15.6% dead.
4. **Endgame is the weakest phase (medium confidence).**
   Val MAE by phase (`model_stats.json`), Phase 13 stable / clean E1:
   opening 63.8 / 65.2 cp, middlegame 170.9 / 169.8 cp, endgame 192.6 / 193.4 cp (Pearson 0.65).
   Endgame is 31.7% of val and 34.6% of train, yet carries the largest absolute error.
5. **Model error is far above the label-noise floor (medium confidence; small noise sample n=48).**
   On 48 val FENs Stockfish 19 depth 12 vs depth 16 disagree by MAE 35.1 cp (median 13.0, r=0.978);
   val labels (depth 14) vs depth 12 now: MAE 29.2 cp. Model MAE is ~153 cp → ~120 cp is approximation
   error (representation + capacity + optimization), not label noise.
6. **Feature sparsity is not a bottleneck (high confidence).**
   Of 1,728 inputs, 64 are physically impossible and never activate (pawns/kings on ranks 1/8), 144
   occur <100 times; median count 1,367, max 1.18M. No rare-feature starvation.

### A.3 Offline model comparison (depth-14 frozen sets, `diagnosis/model_stats.json`)

| model | params | val MAE | test_v4 | test_b3 | test_b4_clean | val r |
|---|---:|---:|---:|---:|---:|---:|
| Phase 13 stable `exp_hyb_h128` | 225,473 | 153.13 | 170.18 | 135.49 | 143.77 | 0.6409 |
| Phase 14 `clean_exp_hyb_h128_sf12` | 225,473 | 153.21 | 170.93 | 136.70 | 145.89 | 0.6363 |
| Phase 14 `clean_exp_hyb_h128_sf12_wdl` | 225,473 | 153.50 | 169.98 | 135.58 | 144.17 | 0.6349 |
| Phase 14 `exp_hyb_h128_sf12` (pre-fix) | 225,473 | 152.65 | 170.86 | 137.13 | 145.96 | 0.6407 |

**Conclusion:** no Phase 14 candidate beats Phase 13 stable offline; WDL auxiliary supervision gave
no consistent gain (val/test MAE level, benchmark mean cp loss 91.69 vs 93.40 but exact match lower);
the pre-fix checkpoint used in the 300-game duel is statistically level with Phase 13 offline.

## B. Search diagnosis

### B.1 Engine measured behaviour (`diagnosis/engine_stats.json`)

| engine / model | nodes 6000 mean depth | go time | NPS (nodes/engine ms) | 100 ms: depth / nodes / wall |
|---|---:|---:|---:|---|
| nz13 + Phase 13 stable | 5.6 (median 5.0, 10% ≤4) | 6.23 ms | 962,566 | 11.6 / 73,699 / 94.7 ms |
| nz14 + clean E1 | 5.8 (median 5.5, 10% ≤4) | 6.47 ms | 927,835 | 12.2 / 86,406 / 94.8 ms |

- Nominal depth at 6000 nodes is only ~5.7 because alpha-beta effective branching is ≈ 4.4–4.6;
  tactical `seldepth` (qsearch) extends leaves. Inference is single-threaded, deterministic.
- NPS difference nz13 vs nz14 is 3.6% (noise/accumulator layout); **inference speed did not change**
  between the two binaries, so the duel's time-control split cannot be attributed to speed.
- 2/30 sampled benchmark positions are mates solved; 10% of positions reach only depth ≤4 at 6000 nodes.
- 100 ms games: wall stays within ~2–5 ms of the target; no overrun observed.

### B.2 Search logic weaknesses (code inspection + measurements)

1. **Countermove heuristic was dead code (high confidence, found and fixed in Phase 15).**
   In `experimental/phase14/engine/search.hpp`, `prev_move` is set to `MOVE_NONE` at `run()` (line 533)
   and again for every root move (line 472) and is **never assigned the move actually played**. Hence
   `score_moves` line 210 (`cm = prev_move ? … : MOVE_NONE`) always reads `MOVE_NONE`, and the counter
   write at line 256 (`if (prev_move) counter[…] = m`) never fires. `nz15` fixes this (search_root
   sets `prev_move = m`; negamax saves/sets/restores `prev_move`), gated by UCI option `CounterMove`
   so exact legacy parity with `CounterMove=0` can be verified (19/19 identical bestmove/score/PV).
2. **Single-slot transposition table, no generation/aging; TT depth replacement rule is shallow.**
   Not a correctness bug, but long games at fast TC may thrash entries. Untested effect (low priority).
3. **Fixed time allocation `rem/30 + 0.75·inc`**, soft 0.75×, hard min(rem/2, 3×). Measured: candidate
   and opponent move times match within 1% at all TCs (8.747 vs 8.83 s; 2.655 vs 2.659 s; 0.916 vs
   0.929 s); no overruns; one candidate forfeit at 10+0 (game 10) and none at 3+0/1+0. No systematic
   time-management defect found (medium confidence; fixed 30 moves is conservative in long games).
4. **Evaluation–search coupling:** tactical benchmark at 6000 nodes shows 9.0% missed-win positions
   and 10.2% blunders for Phase 13 stable; endgame suite exact match is only 34.6% vs 60.2% tactical.
   Because search depth is shallow (~5.7), static-eval quality directly drives leaf decisions; the
   endgame gap implicates evaluation more than search flow. Reduction/pruning errors cannot be fully
   separated with the current artifacts (medium confidence).

## C. Chess-understanding and game-level diagnosis

### C.1 Frozen tactical/endgame benchmark (1,131 rows, 6,000 nodes; Phase 14 results)

| candidate | exact % | top-3 % | mean cp loss (cap 1000) | blunder % (≥300cp) | missed-win % | tactical exact % | endgame exact % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 13 stable baseline | **50.04** | **73.83** | 93.40 | 10.17 | 9.02 | **60.18** | **34.60** |
| clean E1 (`clean_exp_hyb_h128_sf12`) | 49.34 | 71.97 | 96.89 | 9.81 | 9.02 | 59.88 | 33.26 |
| clean E3 (`..._wdl`) | 49.16 | 72.77 | **91.69** | **9.37** | **8.58** | 58.71 | 34.60 |
| clean E2 (`clean_exp_hyb2_h128_sf12`) | 48.10 | 71.35 | 97.38 | 10.34 | 9.73 | 57.83 | 33.26 |
| pre-fix `exp_hyb_h128_sf12_wdl` | 49.69 | 73.74 | 94.79 | 9.37 | 9.28 | 60.18 | 33.71 |

Weakest benchmark categories for clean E1: ending 33.3% exact, sacrifice 33.0% exact, quiet_tactical
58.6% exact but 24.3% blunder. This matches A.2(4): endgames and quiet tactical positions.

### C.2 Game-level analysis (diagnostic Stockfish 19 depth 10 reference, 15 sampled games per TC)

`diagnosis/game_analysis.json` (47 games, 5,000+ moves; SF is a diagnostic reference, not ground truth):

| TC | candidate CPL (mean) | opponent CPL | candidate blunder % ≥200 | opponent blunder % | cand missed-win % | opp missed-win % |
|---|---:|---:|---:|---:|---:|---:|
| 10+0 | 29.2 | 28.3 | 1.70 | 1.70 | 0.00 | 0.09 |
| 3+0 | 30.9 | 32.5 | 2.48 | 2.08 | 0.30 | 0.00 |
| 1+0 | 37.7 | 40.1 | 2.93 | 2.83 | 0.11 | 0.34 |

Phase splits (candidate): opening CPL 24–30, middlegame 31–47, endgame 18–37. Middles are where most
centipawn loss accumulates; endgame CPL is not worse than middlegame in actual games, while endgame
*static prediction* MAE is worst (192 cp) — the network's endgame score is noisy but the search
still picks reasonable moves (bridging blanks/mates compensate).
Classification of observed failures: middlegame tactical/positional errors (largest share), king
safety/loose pieces implied by blunder-like CPL drops (≥200 cp) at 1.7–2.9% of moves, missed wins
rare (<0.35%). Sample size (≈15 games/TC) gives wide uncertainty; these are directional results.

## D. Time-control diagnosis of the 300-game duel

Full result (`duel_stats.json`; candidate = nz14 binary + **pre-fix** `models/exp_hyb_h128_sf12`,
opponent = nz13 binary + Phase 13 stable model):

| TC | all games (W-D-L, incl. forfeits) | score % | normal play W-D-L | normal score % | Elo (95% CI, all) | forfeits cand / opp |
|---|---:|---:|---:|---:|---|---|
| 10+0 | 41-13-46 | 47.5 | 39-13-45 | 46.9 | −15.4 (−79.9, +48.7) | 1 / 2 |
| 3+0 | 30-28-42 | 44.0 | 29-28-42 | 43.4 | −32.7 (−93.6, +27.6) | 0 / 1 |
| 1+0 | 51-15-34 | 58.5 | 48-15-34 | 57.2 | +51.7 (−12.1, +116.7) | 0 / 3 |

Terminations: 84/71/82 checkmates, 7/18/10 threefold, 4/5/4 fifty-move; 0 illegal moves, 0 overruns.

Evidence-based conclusions:
1. **All three 95% CIs include 0 and have opposite signs → no TC-specific difference is established
   (high confidence).** With n=100, SE ≈ 26 Elo per series.
2. **The bullet "gain" is partly forfeits and mostly noise:** 1+0 has 3 opponent time forfeits; normal
   play is +50.5 Elo (−13.0, +117.5), still not significant. Candidate's own time forfeit occurred at
   10+0 (game 10).
3. **Not caused by inference speed:** single-thread NPS is equal (Section B.1).
4. **Not caused by time allocation:** candidate mean move time equals opponent within 1% at every TC
   (8.747 vs 8.83 s, 2.655 vs 2.659 s, 0.916 vs 0.929 s), and think time when winning/drawing/losing
   differs by <5% at 10+0 and <6% at 3+0.
5. **Decision quality difference is tiny and not monotone in TC:** paired CPL difference
   (candidate − opponent) = +0.9 cp at 10+0, −1.6 at 3+0, −2.4 at 1+0; blunder rates are within
   0.5% at 10+0 and 1+0. With this sample size the CPL differences are within noise.
6. **Confound:** the duel compared a pre-fix checkpoint (models/) on a newer binary against the stable
   checkpoint on the older binary. It does not isolate Phase 14's relabeled clean model or any search
   change. The TC split should not be used to select a model.

## E. Summary of root causes (ranked by expected impact × risk)

| # | root cause | evidence | confidence | Phase 15 action |
|---|---|---|---|---|
| 1 | Optimization schedule too short (best epoch = final epoch) | model cards/metrics | high | 40-epoch cosine, E1 baseline |
| 2 | Disjoint white/black embeddings + no file mirroring waste capacity/data | code + data balance | high / medium impact | shared 864-input layouts (E2, E3) |
| 3 | ReLU + 32-wide layer-2 with 16–19% dead neurons and compressed calibration | activation stats | medium | clipped ReLU / SCReLU (E4, E7) |
| 4 | Endgame prediction error largest (192 cp MAE, 33% exact) | phase stats + benchmark | medium | endgame phase re-weighting (E6), more capacity (E5) |
| 5 | Countermove heuristic dead code | search.hpp:472/210/256 | high (bug) | fixed in nz15, match-tested |
| 6 | 10+0 time forfeit with fixed 30-move allocation | duel records | low (1 game) | monitored, no change unless matches show harm |
| 7 | Duel TC split non-reproducible / confounded | CIs, NPS, time use, CPL | high (inconclusive) | all comparisons on same binary, paired openings, CIs |

Unverified hypotheses (to be tested in Phase 15 experiments, not assumed): whether the extra
capacity of H256 survives independent tests, whether WDL auxiliary loss helps once training converges,
and whether any search-parameter change (SEE quiet pruning, LMR) improves strength at fixed nodes.
