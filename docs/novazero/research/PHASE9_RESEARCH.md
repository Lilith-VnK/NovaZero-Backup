# NovaZero Phase 9 research — phase-conditioned neural intelligence & search co-design

Status: experimental research phase (2026-12-18). Not a release milestone.
Baseline: Phase 5 official (`release/NovaZero2_GMStyle/`, manifest sha256 verified in
`artifacts/phase9/preservation/baseline_hashes.json`). No candidate is promoted automatically.

## 1. Problem statement

Phase 8 established:

- The neural evaluator is the single dominant component (−326 ± 82 Elo without it).
- `top1` on small eval sets does not predict playing strength (Spearman 0.5 over 2 models, n=9 time controls).
- The endgame is the weakest phase: endgame top-1 0.338 (candidate) vs 0.294 (Phase 5) on `gm_v3_test`,
  and Phase 7/8 candidates lose their edge at ≥100 ms budgets.

Phase 9 tests one core hypothesis: **conditioning evaluation computation on the position's
characteristics (game phase / material) improves playing strength, not just validation accuracy.**

## 2. Conditioning signal design (position characteristics, not ply count)

The protocol requires phase identification from meaningful position characteristics. NovaZero's
HalfKP input already contains the material information implicitly, but a conditioning signal must be
explicit and cheap at inference (it runs inside the native searcher at every node). Two signals are
defined and compared:

1. **Material-phase signal (primary).** From the FEN board part: total non-king material points
   `M = Σ piece values` (P=1, N/B=3, R=5, Q=9), both sides combined. The starting position has
   `M = 2 × (8·1 + 2·3 + 2·3 + 2·5 + 9) = 78`. A position is *endgame* when `M <= 22` (an endgame
   threshold chosen on the empirical `union_v3` train distribution: p10 41, median 68; `M <= 22`
   covers ~0.9% of train rows and a larger share of GM broadcast endgames), else *non-endgame*.
   It is intrinsic to the position, not the move number.
2. **Ply signal (control).** `ply < 12` opening, `12–35` middlegame, `≥ 36` endgame — used only as a
   control to show material-based conditioning is not merely a ply proxy.

Piece-count experts (Consilium-style) are the k-bucket generalization of signal 1: with 4 heads the
material cut points are `(22, 44, 62]` giving buckets `[0–22], (22–44], (44–62], (62–78]`. The same
cut-point rule (`phase_signal.expert_cut_points`) defines any head count: the first `n-1` cuts come
from those edges, and higher head counts continue evenly to `M = 78`. Promotions can push material
above 78; those positions clamp to the last head. The native evaluator and the Python inference /
training paths share this rule (regression-tested at the 22/44/62 boundaries).

## 3. Architecture candidates (conditional computation)

All candidates keep the Phase 5 trunk (sparse HalfKP(+PSQT) embedding → 64→64 clamped MLP) so the
native incremental accumulator is reusable, and differ only in how the head(s) consume the trunk:

| id | head design | params added (H=64) |
|---|---|---|
| `shared` | one WDL+policy head (Phase 5/7 baseline shape) | 0 |
| `phase2` | 2 WDL heads (endgame / rest) + 1 shared policy, hard-gated by material-phase signal | +2×(64×3+3) = 390 |
| `piece4` | 4 WDL heads, hard-selected by material-points bucket | +3×195 = 585 |
| `gate` | soft gate g∈[0,1] from material signal → `g·WDL_a + (1−g)·WDL_b` (gated mixture, smooth variant) | +390 + gate MLP (material → 8 → 1) |
| `phase2_moe_input` | 2 input-block experts (two 41601×64 embedding tables, gated by material signal) | +2.66 M (deferred to GPU scale) |

Notes:

- Hard head gating costs ~nothing at inference: the phase signal is computed once per search node
  from the material count, and only one 64×3 head is applied. This is the cheap, native-friendly form
  of conditional computation.
- Soft gating (dense mixture) doubles head FLOPs but is differentiable everywhere; useful to measure
  whether hard selection loses anything.
- Input-block MoE (two full embedding tables) is the Consilium-proven shape but costs ~2.7 M params
  for H=64 and doubles accumulator memory; deferred — it cannot be trained meaningfully at CPU scale
  (407k train rows / 16 cores), and Phase 8's protocol says do not scale architecture before data
  limits are understood.

## 4. Comparison plan (protocol requirement: strength, not just validation accuracy)

1. Train `shared`, `phase2`, `piece4`, `gate` on the frozen union_v3 split (identical seeds/epochs,
   600 CPU steps like Phase 7/8 candidates, identical data order) → identical-budget comparison.
2. Evaluate on frozen eval sets (`eval60`, `v4_test`, `gm_v3_test`) overall and **by material-phase
   bucket** (new: per-bucket top-1/CE/Brier/ECE, not ply buckets).
   Report model size, params, inference latency (µs/position, native vs numpy), memory.
3. Strength: each candidate vs Phase 5 release, matched openings, 6000 nodes, 96 games; the best
   candidate additionally at 12000 nodes and 100 ms. SPRT bounds ±50, documented decision.
4. Search co-design ablations (component level): policy ordering on/off, LMR on/off, second-model
   ensemble on/off, and — new — **phase-conditioned head on/off** with everything else fixed, at
   64-game minimum per ablation, CIs reported.
5. Neural evaluator investigation on the winning configuration: WDL calibration by phase bucket,
   eval stability across depths (score coherence between depth d and d+2 at fixed nodes),
   draw prediction rate by phase, latency under search load.

## 5. Metrics that count

- Primary: Elo vs Phase 5 at 6000 nodes (matched openings, SPRT decision, 96 games min).
- Co-primary: endgame-bucket WDL top-1/CE on `gm_v3_test` and `v4_test` (must not regress while Elo
  holds or improves).
- Cost: params, export size, native inference latency (µs/eval), peak RSS during search.
- Soundness guards for style work: forced-tactics defense rate (must not drop), blunder rate vs
  Phase 5 at equal budget.

## 6. Decision rule (final)

- Promote only if: 6000-node Elo > 0 with CI excluding 0, no regression at 12000/100 ms (CI includes 0
  or positive), endgame-bucket CE improves on gm_v3_test, latency penalty < 10%.
- Otherwise record `no_promotion` and keep the Phase 5 release. Inconclusive → inconclusive, stated
  as such.
