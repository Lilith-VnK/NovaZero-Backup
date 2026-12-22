# NovaZero Phase 15 — Experiment Plan

All experiments write under `artifacts/phase15/`; nothing in `release/`, `artifacts/phase13/`,
`artifacts/phase14/`, or `configs/phase14_*` is modified. Baseline reference for every comparison is
Phase 13 stable (`release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13`, sha256 `bdcf16b4…d600f4`).

## Hypotheses and variables

| id | hypothesis | single changed variable | candidate | config |
|---|---|---|---|---|
| H1 | Phase 14 hybrid was undertrained; a converged schedule improves offline accuracy and strength | epochs 12 → 40, cosine to 5e-5 | E1 `p15_e1_h128_legacy_relu_e40` | `configs/phase15_h128_legacy_e40.yaml` |
| H2 | Shared white/black weights improve data efficiency | layout legacy(1728) → shared(864) | E2 `phase15_e2_h128_shared_relu_e40` | `configs/phase15_e2_...yaml` |
| H3 | Horizontal mirroring by own-king file improves generalization | shared → shared_mirror | E3 `phase15_e3_h128_shared_mirror_relu_e40` | `configs/phase15_e3_...yaml` |
| H4 | Bounded squared activation improves fit/strength | ReLU → SCReLU | E4 `phase15_e4_h128_shared_mirror_screlu_e40` | `configs/phase15_e4_...yaml` |
| H4b | Clipped ReLU vs SCReLU | ReLU → CReLU | E7 `phase15_e7_h128_shared_mirror_crelu_e40` | `configs/phase15_e7_...yaml` |
| H5 | Moderate capacity increase helps once shared/mirrored | H128/H2 32 → H256/H2 48 | E5 `phase15_e5_h256_shared_mirror_screlu_e40` | `configs/phase15_e5_...yaml` |
| H6 | Endgame underweighting contributes to largest endgame MAE | phase weights [1,1,1] → [1,1,2] | E6 `phase15_e6_h128_shared_mirror_screlu_endgame2_e40` | `configs/phase15_e6_...yaml` |
| H7 | Countermove heuristic was dead code; fixing it improves search efficiency/strength | `CounterMove=0` → `1` (same net, same binary) | nz15 option ablation | match configs |

Fixed across E1–E7: data (734,709-row clean corpus), clip ±2000, Huber β=2.0, AdamW lr 2e-3 → 5e-5
cosine, batch 4096, weight decay 1e-5, seed 15, threads 2, 40 epochs, scale 100 cp.

## Metrics

1. **Offline (primary screen):** val MAE / Pearson / sign accuracy and frozen depth-14 test MAE on
   `test_v4`, `test_b3`, `test_b4_clean`; per-phase MAE; hidden-neuron utilisation and calibration
   computed by `eval_model15`-style analysis. Reported in each candidate `model_card.json`.
2. **Frozen tactical/endgame benchmark** (`artifacts/phase14/benchmarks/tactical_endgame_v1.json`,
   1,131 rows, 6000 nodes): exact%, top-3%, mean cp loss (cap 1000), blunder% ≥300cp, missed-win%,
   tactical/endgame suite splits.
3. **Engine performance:** `go nodes 6000` mean depth, go time, NPS; `go movetime 100` wall/depth;
   compared to baseline `diagnosis/engine_stats.json`.
4. **Playing strength:** head-to-head matches with paired openings, colour-reversed pairs:
   - primary: 6000 nodes/move, identical binary (`nz15`) for both sides to isolate the network; and
     the candidate vs Phase 13 stable on the same binary; plus a binary-level check against nz13/nz14
     for external validity;
   - secondary: time controls 1+0 and 3+0 with the real clock manager (limited game counts on 2 vCPU);
   - report W-D-L, score%, Elo + 95% CI (score-variance normal approximation), forfeits separated
     from normal play, illegal/overrun counts, crashes.
5. **Statistical protocol:** fixed game counts, paired openings, no early stopping on results;
   conclude "stronger" only when the 95% CI of Elo excludes 0 in favour of the candidate; otherwise
   report the point estimate and required N for 80% power (two-sided α=0.05) at the observed effect.

## Candidate accepted as Phase 15 recommendation if

- parity/correctness tests pass (legacy model parity with nz14 at CounterMove=0; Python/C++ feature
  and eval parity for the new layout; `eval` command correct; no illegal moves/time overruns in
  matches);
- frozen test MAE (`test_b4_clean`) improves on Phase 13 stable's 143.77 cp and on clean E1's 145.89 cp,
  without worse `test_v4`/`test_b3` MAE (tolerance 0.5 cp);
- frozen benchmark at 6000 nodes is not worse than Phase 13 stable on exact% / mean cp loss by more
  than noise, preferring improvement;
- fixed-node match vs Phase 13 stable (same nz15 binary, ≥ 400 games) shows positive Elo with 95% CI
  excluding 0; otherwise the candidate is reported as not demonstrated stronger and the report states
  the sample size needed;
- NPS ≥ 90% of nz14 baseline on the same model;
- no regression in existing tests (`tests/`).

## Resource budget

2 vCPU, 12 GB RAM. Training ~7 min (H128) / ~15 min (H256) per candidate; benchmark 1131 positions
~1 min at 2 workers; 6000-node match 200 games ~5–10 min at 2 workers; time-control matches limited to
≤ 40 games per TC and reported with wide CIs. If compute blocks a planned comparison, the report names
the exact missing run and command.

## Stage order

1. Baseline reproduction: audit hashes, engine NPS/depth, offline baseline metrics, benchmark numbers
   (Phase 14 artifacts re-read).
2. Root-cause experiments: E1 (schedule), E2 (shared), E3 (mirror) offline screening.
3. Activation/capacity/weighting: E4, E7, E5, E6 offline screening.
4. Engine parity tests and search ablation (CounterMove on/off at fixed nodes).
5. Candidate selection: top models → frozen benchmark → fixed-node matches vs Phase 13 stable and
   clean E1; time-control sanity matches.
6. Final artifacts: RESULTS.md, FINAL_REPORT.md, model registry with SHA256s, verify script and
   performance budget check.
