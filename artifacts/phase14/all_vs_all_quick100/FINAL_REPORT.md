# NovaZero Phase 14 — All-vs-All Tournament Report

- Status: **TOURNAMENT_COMPLETE**
- Generated: 2026-12-21T07:33:39Z
- Data directory: `artifacts/phase14/all_vs_all_quick100`
- Games completed: 100
- Models: 9; pairings: 36 (extended: 0)
- Engine: `experimental/phase14/engine/nz14` (sha256 `469a917bd000bfdc3bd88d57c145ba0ac4b0e40d9ee41c9ec604ad0a5ded0042`)
- Config sha256: `96bd67a4b9964e176d10ff6df25a7bffad89878a195deb8b548c2d2374a90c6f`; openings sha256: `0fe18959bb426b66b979330b0dcbb66f7fc06de8fed6ff6c1330765c23ec34e2`
- Time control: 10+0 (initial 600000 ms, increment 0 ms, soft_fraction 0.0015, soft_min_ms 100, max_plies 400)

## Headline results

- Overall strongest (observed rank 1 by Bradley-Terry Elo): **exp_hyb_h128_sf12**
- Statistically established as best (significant after Holm-Bonferroni against every other model): **no**
- Models not significantly beaten by the leader: exp_hyb_h128_sf12, clean_exp_hyb_h128_sf12, clean_exp_hyb_h128_sf12_wdl, exp_hyb_h128_sf12_wdl
- Strongest CLEAN candidate: **clean_exp_hyb_h128_sf12**
- Weakest valid candidate: **smoke_hybrid**

Observed rank is a point estimate ordered by Elo. Statistical significance comes from the paired-opening cluster z-test with Holm-Bonferroni correction across all 36 pairings (alpha = 0.05); top-group members are statistically indistinguishable from the leader at that level.

## Final ranking

| Rank | Model | Eligibility | Score % | Elo | Elo 95% CI | W-D-L | Games | White % | Black % | Avg ms/move | Avg nodes/move | Significantly beats |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | exp_hyb_h128_sf12 | SUPERSEDED_PRE_FIX | 77.5 | 342.2 | [72.8, 582.5] | 14-3-3 | 20 | 90.0 | 65.0 | 776.7 | 691501 | clean_exp_hyb2_h128_sf12, exp_hyb2_h128_sf10, exp_hyb2_h128_sf12, smoke_hyb2, smoke_hybrid |
| 2 | clean_exp_hyb_h128_sf12 | CLEAN | 73.3 | 282.3 | [17.4, 483.3] | 20-4-6 | 30 | 73.3 | 73.3 | 771.1 | 666756 | clean_exp_hyb2_h128_sf12, exp_hyb2_h128_sf10, smoke_hyb2, smoke_hybrid |
| 3 | clean_exp_hyb_h128_sf12_wdl | CLEAN | 70.0 | 271.3 | [-73.9, 524.4] | 12-4-4 | 20 | 75.0 | 65.0 | 776.7 | 716445 | clean_exp_hyb_h128_sf12, exp_hyb2_h128_sf10, smoke_hyb2, smoke_hybrid |
| 4 | exp_hyb_h128_sf12_wdl | SUPERSEDED_PRE_FIX | 66.7 | 218.8 | [-123.1, 453.2] | 10-4-4 | 18 | 66.7 | 66.7 | 783.9 | 752401 | clean_exp_hyb2_h128_sf12, exp_hyb_h128_sf12, smoke_hyb2, smoke_hybrid |
| 5 | exp_hyb2_h128_sf12 | SUPERSEDED_PRE_FIX | 62.5 | 204.8 | [-105.6, 396.8] | 11-3-6 | 20 | 55.0 | 70.0 | 767.4 | 667856 | exp_hyb2_h128_sf10, exp_hyb_h128_sf12_wdl, smoke_hyb2, smoke_hybrid |
| 6 | clean_exp_hyb2_h128_sf12 | CLEAN | 43.8 | 13.1 | [-377.1, 172.8] | 13-2-17 | 32 | 43.8 | 43.8 | 773.3 | 637362 | smoke_hyb2, smoke_hybrid |
| 7 | exp_hyb2_h128_sf10 | SUPERSEDED_PRE_FIX | 40.0 | -5.5 | [-1128.0, 188.8] | 7-2-11 | 20 | 35.0 | 45.0 | 785.5 | 627452 | exp_hyb_h128_sf12_wdl, smoke_hyb2, smoke_hybrid |
| 8 | smoke_hyb2 | EXPERIMENTAL | 10.0 | -1327.0 | [-1500.0, -1188.0] | 2-0-18 | 20 | 10.0 | 10.0 | 707.4 | 692732 | smoke_hybrid |
| 9 | smoke_hybrid | EXPERIMENTAL | 0.0 | -1500.0 | [-1500.0, -1500.0] | 0-0-20 | 20 | 0.0 | 0.0 | 715.9 | 769458 | none |

Score % 95% intervals are Wilson intervals; Elo 95% intervals are opening-cluster bootstrap percentile intervals (2000 resamples, seed 20261221).

## Pairwise score matrix (% from row model's perspective)

| Model | exp_hyb2_h128_sf10 | exp_hyb2_h128_sf12 | exp_hyb_h128_sf12 | exp_hyb_h128_sf12_wdl | smoke_hyb2 | smoke_hybrid | clean_exp_hyb2_h128_sf12 | clean_exp_hyb_h128_sf12 | clean_exp_hyb_h128_sf12_wdl |
|---|---|---|---|---|---|---|---|---|---|
| exp_hyb2_h128_sf10 | — | 0.0 | 0.0 | 75.0 | 100.0 | 100.0 | 50.0 | 12.5 | 0.0 |
| exp_hyb2_h128_sf12 | 100.0 | — | 0.0 | 75.0 | 100.0 | 100.0 | 75.0 | 25.0 | 50.0 |
| exp_hyb_h128_sf12 | 100.0 | 100.0 | — | 25.0 | 100.0 | 100.0 | 100.0 | 50.0 | 50.0 |
| exp_hyb_h128_sf12_wdl | 25.0 | 25.0 | 75.0 | — | 100.0 | 100.0 | 87.5 | 50.0 | 50.0 |
| smoke_hyb2 | 0.0 | 0.0 | 0.0 | 0.0 | — | 100.0 | 0.0 | 0.0 | 0.0 |
| smoke_hybrid | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | — | 0.0 | 0.0 | 0.0 |
| clean_exp_hyb2_h128_sf12 | 50.0 | 25.0 | 0.0 | 12.5 | 100.0 | 100.0 | — | 0.0 | 62.5 |
| clean_exp_hyb_h128_sf12 | 87.5 | 75.0 | 50.0 | 50.0 | 100.0 | 100.0 | 100.0 | — | 12.5 |
| clean_exp_hyb_h128_sf12_wdl | 100.0 | 50.0 | 50.0 | 50.0 | 100.0 | 100.0 | 37.5 | 87.5 | — |

## Statistical significance

- clean_exp_hyb2_h128_sf12 vs clean_exp_hyb_h128_sf12: 4 games, W-D-L 0-0-4, score 0.0%, Elo diff -381.7 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=clean_exp_hyb_h128_sf12
- clean_exp_hyb2_h128_sf12 vs clean_exp_hyb_h128_sf12_wdl: 4 games, W-D-L 2-1-1, score 62.5%, Elo diff 88.7 [0.0, 190.8], p=0.3173, p_holm=1.0000, significant=False, stronger=clean_exp_hyb2_h128_sf12
- clean_exp_hyb_h128_sf12 vs clean_exp_hyb_h128_sf12_wdl: 4 games, W-D-L 0-1-3, score 12.5%, Elo diff -338.0 [-1600.0, -190.8], p=0.0027, p_holm=0.0324, significant=True, stronger=clean_exp_hyb_h128_sf12_wdl
- exp_hyb2_h128_sf10 vs clean_exp_hyb2_h128_sf12: 4 games, W-D-L 2-0-2, score 50.0%, Elo diff 0.0 [-1600.0, 1600.0], p=1.0000, p_holm=1.0000, significant=False, stronger=None
- exp_hyb2_h128_sf10 vs clean_exp_hyb_h128_sf12: 4 games, W-D-L 0-1-3, score 12.5%, Elo diff -338.0 [-1600.0, -190.8], p=0.0027, p_holm=0.0324, significant=True, stronger=clean_exp_hyb_h128_sf12
- exp_hyb2_h128_sf10 vs clean_exp_hyb_h128_sf12_wdl: 2 games, W-D-L 0-0-2, score 0.0%, Elo diff -279.6 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=clean_exp_hyb_h128_sf12_wdl
- exp_hyb2_h128_sf10 vs exp_hyb2_h128_sf12: 2 games, W-D-L 0-0-2, score 0.0%, Elo diff -279.6 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb2_h128_sf12
- exp_hyb2_h128_sf10 vs exp_hyb_h128_sf12: 2 games, W-D-L 0-0-2, score 0.0%, Elo diff -279.6 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb_h128_sf12
- exp_hyb2_h128_sf10 vs exp_hyb_h128_sf12_wdl: 2 games, W-D-L 1-1-0, score 75.0%, Elo diff 190.8 [190.8, 190.8], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb2_h128_sf10
- exp_hyb2_h128_sf10 vs smoke_hyb2: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb2_h128_sf10
- exp_hyb2_h128_sf10 vs smoke_hybrid: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb2_h128_sf10
- exp_hyb2_h128_sf12 vs clean_exp_hyb2_h128_sf12: 4 games, W-D-L 3-0-1, score 75.0%, Elo diff 190.8 [0.0, 1600.0], p=0.3173, p_holm=1.0000, significant=False, stronger=exp_hyb2_h128_sf12
- exp_hyb2_h128_sf12 vs clean_exp_hyb_h128_sf12: 4 games, W-D-L 1-0-3, score 25.0%, Elo diff -190.8 [-1600.0, 0.0], p=0.3173, p_holm=1.0000, significant=False, stronger=clean_exp_hyb_h128_sf12
- exp_hyb2_h128_sf12 vs clean_exp_hyb_h128_sf12_wdl: 2 games, W-D-L 0-2-0, score 50.0%, Elo diff 0.0 [0.0, 0.0], p=1.0000, p_holm=1.0000, significant=False, stronger=None
- exp_hyb2_h128_sf12 vs exp_hyb_h128_sf12: 2 games, W-D-L 0-0-2, score 0.0%, Elo diff -279.6 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb_h128_sf12
- exp_hyb2_h128_sf12 vs exp_hyb_h128_sf12_wdl: 2 games, W-D-L 1-1-0, score 75.0%, Elo diff 190.8 [190.8, 190.8], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb2_h128_sf12
- exp_hyb2_h128_sf12 vs smoke_hyb2: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb2_h128_sf12
- exp_hyb2_h128_sf12 vs smoke_hybrid: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb2_h128_sf12
- exp_hyb_h128_sf12_wdl vs clean_exp_hyb2_h128_sf12: 4 games, W-D-L 3-1-0, score 87.5%, Elo diff 338.0 [190.8, 1600.0], p=0.0027, p_holm=0.0324, significant=True, stronger=exp_hyb_h128_sf12_wdl
- exp_hyb_h128_sf12_wdl vs clean_exp_hyb_h128_sf12: 2 games, W-D-L 1-0-1, score 50.0%, Elo diff 0.0 [0.0, 0.0], p=1.0000, p_holm=1.0000, significant=False, stronger=None
- exp_hyb_h128_sf12_wdl vs clean_exp_hyb_h128_sf12_wdl: 2 games, W-D-L 1-0-1, score 50.0%, Elo diff 0.0 [0.0, 0.0], p=1.0000, p_holm=1.0000, significant=False, stronger=None
- exp_hyb_h128_sf12_wdl vs smoke_hyb2: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb_h128_sf12_wdl
- exp_hyb_h128_sf12_wdl vs smoke_hybrid: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb_h128_sf12_wdl
- exp_hyb_h128_sf12 vs clean_exp_hyb2_h128_sf12: 4 games, W-D-L 4-0-0, score 100.0%, Elo diff 381.7 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb_h128_sf12
- exp_hyb_h128_sf12 vs clean_exp_hyb_h128_sf12: 4 games, W-D-L 1-2-1, score 50.0%, Elo diff 0.0 [0.0, 0.0], p=1.0000, p_holm=1.0000, significant=False, stronger=None
- exp_hyb_h128_sf12 vs clean_exp_hyb_h128_sf12_wdl: 2 games, W-D-L 1-0-1, score 50.0%, Elo diff 0.0 [0.0, 0.0], p=1.0000, p_holm=1.0000, significant=False, stronger=None
- exp_hyb_h128_sf12 vs exp_hyb_h128_sf12_wdl: 2 games, W-D-L 0-1-1, score 25.0%, Elo diff -190.8 [-190.8, -190.8], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb_h128_sf12_wdl
- exp_hyb_h128_sf12 vs smoke_hyb2: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb_h128_sf12
- exp_hyb_h128_sf12 vs smoke_hybrid: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=exp_hyb_h128_sf12
- smoke_hyb2 vs clean_exp_hyb2_h128_sf12: 4 games, W-D-L 0-0-4, score 0.0%, Elo diff -381.7 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=clean_exp_hyb2_h128_sf12
- smoke_hyb2 vs clean_exp_hyb_h128_sf12: 4 games, W-D-L 0-0-4, score 0.0%, Elo diff -381.7 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=clean_exp_hyb_h128_sf12
- smoke_hyb2 vs clean_exp_hyb_h128_sf12_wdl: 2 games, W-D-L 0-0-2, score 0.0%, Elo diff -279.6 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=clean_exp_hyb_h128_sf12_wdl
- smoke_hyb2 vs smoke_hybrid: 2 games, W-D-L 2-0-0, score 100.0%, Elo diff 279.6 [1600.0, 1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=smoke_hyb2
- smoke_hybrid vs clean_exp_hyb2_h128_sf12: 4 games, W-D-L 0-0-4, score 0.0%, Elo diff -381.7 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=clean_exp_hyb2_h128_sf12
- smoke_hybrid vs clean_exp_hyb_h128_sf12: 4 games, W-D-L 0-0-4, score 0.0%, Elo diff -381.7 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=clean_exp_hyb_h128_sf12
- smoke_hybrid vs clean_exp_hyb_h128_sf12_wdl: 2 games, W-D-L 0-0-2, score 0.0%, Elo diff -279.6 [-1600.0, -1600.0], p=0.0000, p_holm=0.0000, significant=True, stronger=clean_exp_hyb_h128_sf12_wdl

## Leaderboard interpretation

- exp_hyb_h128_sf12 (SUPERSEDED_PRE_FIX): rank 1, Elo 342.2 [72.8, 582.5], score 77.5% (Wilson 95% [55.7, 90.4]), significantly beats: clean_exp_hyb2_h128_sf12, exp_hyb2_h128_sf10, exp_hyb2_h128_sf12, smoke_hyb2, smoke_hybrid; indistinguishable from: clean_exp_hyb_h128_sf12, clean_exp_hyb_h128_sf12_wdl
- clean_exp_hyb_h128_sf12 (CLEAN): rank 2, Elo 282.3 [17.4, 483.3], score 73.3% (Wilson 95% [55.6, 85.8]), significantly beats: clean_exp_hyb2_h128_sf12, exp_hyb2_h128_sf10, smoke_hyb2, smoke_hybrid; indistinguishable from: exp_hyb2_h128_sf12, exp_hyb_h128_sf12, exp_hyb_h128_sf12_wdl
- clean_exp_hyb_h128_sf12_wdl (CLEAN): rank 3, Elo 271.3 [-73.9, 524.4], score 70.0% (Wilson 95% [48.1, 85.5]), significantly beats: clean_exp_hyb_h128_sf12, exp_hyb2_h128_sf10, smoke_hyb2, smoke_hybrid; indistinguishable from: clean_exp_hyb2_h128_sf12, exp_hyb2_h128_sf12, exp_hyb_h128_sf12, exp_hyb_h128_sf12_wdl
- exp_hyb_h128_sf12_wdl (SUPERSEDED_PRE_FIX): rank 4, Elo 218.8 [-123.1, 453.2], score 66.7% (Wilson 95% [43.7, 83.7]), significantly beats: clean_exp_hyb2_h128_sf12, exp_hyb_h128_sf12, smoke_hyb2, smoke_hybrid; indistinguishable from: clean_exp_hyb_h128_sf12, clean_exp_hyb_h128_sf12_wdl
- exp_hyb2_h128_sf12 (SUPERSEDED_PRE_FIX): rank 5, Elo 204.8 [-105.6, 396.8], score 62.5% (Wilson 95% [40.9, 80.0]), significantly beats: exp_hyb2_h128_sf10, exp_hyb_h128_sf12_wdl, smoke_hyb2, smoke_hybrid; indistinguishable from: clean_exp_hyb2_h128_sf12, clean_exp_hyb_h128_sf12, clean_exp_hyb_h128_sf12_wdl
- clean_exp_hyb2_h128_sf12 (CLEAN): rank 6, Elo 13.1 [-377.1, 172.8], score 43.8% (Wilson 95% [28.2, 60.7]), significantly beats: smoke_hyb2, smoke_hybrid; indistinguishable from: clean_exp_hyb_h128_sf12_wdl, exp_hyb2_h128_sf10, exp_hyb2_h128_sf12
- exp_hyb2_h128_sf10 (SUPERSEDED_PRE_FIX): rank 7, Elo -5.5 [-1128.0, 188.8], score 40.0% (Wilson 95% [21.9, 61.3]), significantly beats: exp_hyb_h128_sf12_wdl, smoke_hyb2, smoke_hybrid; indistinguishable from: clean_exp_hyb2_h128_sf12
- smoke_hyb2 (EXPERIMENTAL): rank 8, Elo -1327.0 [-1500.0, -1188.0], score 10.0% (Wilson 95% [2.8, 30.1]), significantly beats: smoke_hybrid; indistinguishable from: none
- smoke_hybrid (EXPERIMENTAL): rank 9, Elo -1500.0 [-1500.0, -1500.0], score 0.0% (Wilson 95% [0.0, 16.1]), significantly beats: none; indistinguishable from: none

## Adaptive extensions

Extended pairings: 0 of 36 (100 base games, +100 extension games when the pre-registered rule fires: score-diff CI includes 0, |Elo diff| < 35 or Elo CI width > 100).

| Pairing | A | B | Extended | Games | Reason |
|---|---|---|---|---|---|
| p01 | clean_exp_hyb2_h128_sf12 | clean_exp_hyb_h128_sf12 | None | 4/4 |  |
| p02 | clean_exp_hyb2_h128_sf12 | clean_exp_hyb_h128_sf12_wdl | None | 4/4 |  |
| p03 | clean_exp_hyb2_h128_sf12 | smoke_hyb2 | None | 4/4 |  |
| p04 | clean_exp_hyb2_h128_sf12 | smoke_hybrid | None | 4/4 |  |
| p05 | clean_exp_hyb2_h128_sf12 | exp_hyb2_h128_sf10 | None | 4/4 |  |
| p06 | clean_exp_hyb2_h128_sf12 | exp_hyb2_h128_sf12 | None | 4/4 |  |
| p07 | clean_exp_hyb2_h128_sf12 | exp_hyb_h128_sf12 | None | 4/4 |  |
| p08 | clean_exp_hyb2_h128_sf12 | exp_hyb_h128_sf12_wdl | None | 4/4 |  |
| p09 | clean_exp_hyb_h128_sf12 | clean_exp_hyb_h128_sf12_wdl | None | 4/4 |  |
| p10 | clean_exp_hyb_h128_sf12 | smoke_hyb2 | None | 4/4 |  |
| p11 | clean_exp_hyb_h128_sf12 | smoke_hybrid | None | 4/4 |  |
| p12 | clean_exp_hyb_h128_sf12 | exp_hyb2_h128_sf10 | None | 4/4 |  |
| p13 | clean_exp_hyb_h128_sf12 | exp_hyb2_h128_sf12 | None | 4/4 |  |
| p14 | clean_exp_hyb_h128_sf12 | exp_hyb_h128_sf12 | None | 4/4 |  |
| p15 | clean_exp_hyb_h128_sf12 | exp_hyb_h128_sf12_wdl | None | 2/2 |  |
| p16 | clean_exp_hyb_h128_sf12_wdl | smoke_hyb2 | None | 2/2 |  |
| p17 | clean_exp_hyb_h128_sf12_wdl | smoke_hybrid | None | 2/2 |  |
| p18 | clean_exp_hyb_h128_sf12_wdl | exp_hyb2_h128_sf10 | None | 2/2 |  |
| p19 | clean_exp_hyb_h128_sf12_wdl | exp_hyb2_h128_sf12 | None | 2/2 |  |
| p20 | clean_exp_hyb_h128_sf12_wdl | exp_hyb_h128_sf12 | None | 2/2 |  |
| p21 | clean_exp_hyb_h128_sf12_wdl | exp_hyb_h128_sf12_wdl | None | 2/2 |  |
| p22 | smoke_hyb2 | smoke_hybrid | None | 2/2 |  |
| p23 | smoke_hyb2 | exp_hyb2_h128_sf10 | None | 2/2 |  |
| p24 | smoke_hyb2 | exp_hyb2_h128_sf12 | None | 2/2 |  |
| p25 | smoke_hyb2 | exp_hyb_h128_sf12 | None | 2/2 |  |
| p26 | smoke_hyb2 | exp_hyb_h128_sf12_wdl | None | 2/2 |  |
| p27 | smoke_hybrid | exp_hyb2_h128_sf10 | None | 2/2 |  |
| p28 | smoke_hybrid | exp_hyb2_h128_sf12 | None | 2/2 |  |
| p29 | smoke_hybrid | exp_hyb_h128_sf12 | None | 2/2 |  |
| p30 | smoke_hybrid | exp_hyb_h128_sf12_wdl | None | 2/2 |  |
| p31 | exp_hyb2_h128_sf10 | exp_hyb2_h128_sf12 | None | 2/2 |  |
| p32 | exp_hyb2_h128_sf10 | exp_hyb_h128_sf12 | None | 2/2 |  |
| p33 | exp_hyb2_h128_sf10 | exp_hyb_h128_sf12_wdl | None | 2/2 |  |
| p34 | exp_hyb2_h128_sf12 | exp_hyb_h128_sf12 | None | 2/2 |  |
| p35 | exp_hyb2_h128_sf12 | exp_hyb_h128_sf12_wdl | None | 2/2 |  |
| p36 | exp_hyb_h128_sf12 | exp_hyb_h128_sf12_wdl | None | 2/2 |  |

## Search fairness and cost

Every game used the same engine binary, UCI options ({'Hash': 64, 'Threads': 1}), time control and stopping policy. Per-model search cost:

| Model | Avg thinking ms/move | Avg nodes/move | Illegal | Crashes | Time forfeits |
|---|---|---|---|---|---|
| exp_hyb_h128_sf12 | 776.7 | 691501 | 0 | 0 | 0 |
| clean_exp_hyb_h128_sf12 | 771.1 | 666756 | 0 | 0 | 0 |
| clean_exp_hyb_h128_sf12_wdl | 776.7 | 716445 | 0 | 0 | 0 |
| exp_hyb_h128_sf12_wdl | 783.9 | 752401 | 0 | 0 | 0 |
| exp_hyb2_h128_sf12 | 767.4 | 667856 | 0 | 0 | 0 |
| clean_exp_hyb2_h128_sf12 | 773.3 | 637362 | 0 | 0 | 0 |
| exp_hyb2_h128_sf10 | 785.5 | 627452 | 0 | 0 | 0 |
| smoke_hyb2 | 707.4 | 692732 | 0 | 0 | 0 |
| smoke_hybrid | 715.9 | 769458 | 0 | 0 | 0 |

## Protocol audit

Passed: **True**; failures: none.

| Check | Result |
|---|---|
| tournament_completed | PASS |
| config_hash | PASS |
| openings_bank | PASS |
| model_integrity | PASS |
| engine_binary | PASS |
| pairing_coverage | PASS |
| games_protocol | PASS |
| model_identity_per_game | PASS |
| pgn_collection | PASS |
| duplicate_games | PASS |
| search_fairness_config | PASS |
| adaptive_extensions | PASS |
| csv_consistency | PASS |
| preservation | PASS |

### Preservation

- `release/` digest: baseline `8ca6685ddb2fbf89f42b83e3c6cb1a14bbc676a9089c8b80030aeaf47614a9da` vs now `8ca6685ddb2fbf89f42b83e3c6cb1a14bbc676a9089c8b80030aeaf47614a9da`
- `backup/` digest: baseline `f735dcdeff4936449d46e6db3986760143ca724f7fa23402b0693af360847944` vs now `f735dcdeff4936449d46e6db3986760143ca724f7fa23402b0693af360847944`
- `artifacts/phase14/` (excluding all_vs_all*): baseline `3c71627b1118b672791ff92bd0e30942fe65e60fb423f8a62117c2b1d1f6e0f5` vs now `3c71627b1118b672791ff92bd0e30942fe65e60fb423f8a62117c2b1d1f6e0f5`
- Stable model `release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13`: `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4` (expected `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`)
- Maia-2 Rapid 2000 `RESULTS.csv`: baseline `865e5f02a0f957fbb914898e1b6c14ce03928a9ece82d303c90286839eafcc14` vs now `865e5f02a0f957fbb914898e1b6c14ce03928a9ece82d303c90286839eafcc14`

## Artifacts

- `MODEL_INVENTORY.csv`, `MODEL_MANIFEST.json` — complete Phase 14 model inventory
- `PAIRINGS.csv`, `RESULTS.csv` — pairing schedule and per-game results
- `RANKING.csv`, `PAIRWISE_MATRIX.csv`, `PAIRWISE_COMPARISONS.csv` — final ranking and head-to-head records
- `STATISTICS.json`, `PROTOCOL_AUDIT.json`, `FINAL_REPORT.md`, `FINAL_REPORT.html`
- `pgn/` — complete PGN collection; `games/` — full game records; `events/` — event log

## Live local chess arena

Start with `npm start` (or the ML AI Code preview) in the repository root; the arena serves on port 3000, reads this data directory and exposes SSE at `/api/events`. Controls: Start, Pause, Resume, Stop; tabs: Live arena, Leaderboard, Compare, Games, Models.

