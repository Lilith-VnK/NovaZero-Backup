# Phase 10 — Technology decisions

Date: 2026-12-19. Each decision cites the measured artifact it rests on.

## TDR-10-01 — Phase 5 remains the official release

Decision: keep `release/NovaZero2_GMStyle/` official; no Phase 9 or Phase 10
candidate promoted.
Evidence: Phase 9 `promotion_decision.json` (no_promotion; failure of 100 ms and
12000-node confirmation checks), Phase 10 audit preservation (15/15 baseline hashes
match), and Phase 10 E10-1 calibrated candidates all <= 0 Elo vs Phase 5 at 6000
nodes. No candidate demonstrated consistent, confirmed improvement.

## TDR-10-02 — Reject post-hoc temperature calibration as a strength fix

Decision: do not promote calibrated exports (E10-1); do not bake union-val T into
candidate exports.
Evidence: calibrated gate_draw05 -43.7 +/- 37.1 vs raw +58.5 +/- 33.7; calibrated
phase7 -0.0 +/- 40.1 vs raw +32.7 +/- 41.8; calibrated shared -73.5 +/- 41.8 vs
raw -58.5 +/- 39.5 (96 games each, 6000 nodes). Calibration improves GM-domain
CE/ECE but is not a playing-strength improvement.

## TDR-10-03 — Evaluation scale is a search-coupled hyperparameter

Decision: any future candidate evaluation must declare its WDL/CP scale and be
compared only against opponents at the same declared scale, or via an explicit
scale-controlled ablation. E10-2 (T=0.5, 0.75, 4.0 dose-response, pre-registered)
showed sharper logits score better at 6000 nodes (T=0.5/0.75 +88.7 ± 38.6/49.0 vs
T=1 +58.5 ± 33.7 vs T=2.51/4.0 −43.7), but the pre-registered E10-4 confirmation
refuted a durable gain at higher budgets: T=0.5 +10.9 ± 34.0 at 12000 nodes and
−58.5 ± 53.3 at 100 ms; T=0.75 +29.0 ± 40.0 and −10.9 ± 53.6. All CI lower bounds
are below zero. No scale change is promoted; scale is a documented hyperparameter,
not an established strength improvement.

## TDR-10-04 — Prefer shared MLP over gated/expert heads on current data

Decision: keep `wdl_experts`/gating available experimentally but not in the default
candidate path.
Evidence: Phase 9 head_off ablation +106.3 +/- 75.0 Elo over gate at 100 ms;
p9_shared (-58.5) vs p9_gate (-29.0) vs p9_gate_draw05 (+58.5) at 6000 nodes. The
E10-3 factorial control (`shared_draw05`, shared MLP + draw weights) scored
+58.5 ± 44.6 (28-56-12) at 6000 nodes, the same mean as gated+draw: draw weighting,
not expert gating, explains the Phase 9 screen gain. No new architecture is adopted
without a pre-registered confirmation across 12000 nodes and 100 ms; E10-4 confirmed
no budget-durable gain for the scale-tuned gate_draw05 arms.

## TDR-10-05 — Dataset quality: correct the endgame record, reduce dense-ply bias

Decision: record `union_v3` endgame share as ~9.1% train / ~11.5% val and
`gm_broadcast_v4` as ~14.4% (not 0.9%—that was v4). Future data work adds a
game-level sampler/stride, per-time-control and dated-title metadata at extraction,
and more verified GM endgame games from licensed sources. Do not blindly oversample
endgame positions or duplicate rows.

## TDR-10-06 — Style guard stays soundness-first; identity objective is unproven

Decision: keep the centipawn margin guard on style move selection; do not claim
Grandmaster identity.
Evidence: unguarded style top-1 mean loss 57.85 cp vs GM reference 39.24 cp; guarded
mean loss 7.34 cp; identity dispersion z=0.42 across 82 held-out identities;
style ablation +/- noise across two 96-game runs. A new identity protocol
(leave-one-player-out, decision-level metrics, sound set) is documented in
`HUMAN_GM_INTELLIGENCE.md` and requires a future implementation + data pass.

## TDR-10-07 — External engines/data: licenses and access constraints

| Technology | License | Status in this environment |
|---|---|---|
| Stockfish (`tools/stockfish/stockfish/`) | GPL-3.0 | source present; no binary built/used in Phase 10 |
| Lc0 (`tools/lc0/src/lc0`) | GPL-3.0 | build blocked: Meson WrapDB 403 via proxy; Maia-1 classic models cannot be run yet |
| Maia-2 (`arXiv:2409.20553`) | research paper / model terms | opponent-only reference; never a trainer or data source |
| Lichess broadcasts (`gm_broadcast_v3/v4`) | CC-BY-SA-4.0 | already in datasets with manifests |
| Lichess standard games (`data_gm_v4`) | CC0-1.0 | already in datasets with manifests |
| Stockfish NNUE trainer | GPL-3.0 | design reference only (feature transformer + quantized MLP) |

No GPL code was copied into NovaZero source during Phase 10. Any future code reuse
must be checked for license compatibility and attribution before integration.

## TDR-10-08 — Verification discipline

Decision: every promotion claim must be backed by a check run on the final tree
(tests, native build, NumPy/native parity, UCI init, matched benchmark JSON, hashes).
Unverified or environment-blocked items (GPU training, Maia matches, Lc0 build) are
reported as open limitations rather than completed work.
