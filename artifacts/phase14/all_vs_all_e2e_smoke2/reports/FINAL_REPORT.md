# NovaZero Phase 14 — All-vs-All Tournament Report

- Status: **TOURNAMENT_COMPLETE_WITH_LIMITATIONS**
- Generated: 2026-12-21T03:29:07Z
- Data directory: `artifacts/phase14/all_vs_all_e2e_smoke2`
- Games completed: 4
- Models: 2; pairings: 1 (extended: 0)
- Engine: `experimental/phase14/engine/nz14` (sha256 `469a917bd000bfdc3bd88d57c145ba0ac4b0e40d9ee41c9ec604ad0a5ded0042`)
- Config sha256: `1a2b2998dd825c31f3631d52640ad66c7cb648cc72777450aedf1aee24094c53`; openings sha256: `0fe18959bb426b66b979330b0dcbb66f7fc06de8fed6ff6c1330765c23ec34e2`
- Time control: 10+0 (initial 600000 ms, increment 0 ms, soft_fraction 0.0015, soft_min_ms 100, max_plies 400)

## Headline results

- Overall strongest (observed rank 1 by Bradley-Terry Elo): **clean_exp_hyb_h128_sf12**
- Statistically established as best (significant after Holm-Bonferroni against every other model): **no**
- Models not significantly beaten by the leader: clean_exp_hyb_h128_sf12
- Strongest CLEAN candidate: **clean_exp_hyb_h128_sf12**
- Weakest valid candidate: **exp_hyb_h128_sf12**

Observed rank is a point estimate ordered by Elo. Statistical significance comes from the paired-opening cluster z-test with Holm-Bonferroni correction across all 1 pairings (alpha = 0.05); top-group members are statistically indistinguishable from the leader at that level.

## Final ranking

| Rank | Model | Eligibility | Score % | Elo | Elo 95% CI | W-D-L | Games | White % | Black % | Avg ms/move | Avg nodes/move | Significantly beats |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | clean_exp_hyb_h128_sf12 | CLEAN | 50.0 | 0.0 | [-95.4, 95.4] | 1-2-1 | 4 | 75.0 | 25.0 | 802.9 | 867650 | none |
| 2 | exp_hyb_h128_sf12 | SUPERSEDED_PRE_FIX | 50.0 | 0.0 | [-95.4, 95.4] | 1-2-1 | 4 | 75.0 | 25.0 | 794.9 | 841146 | none |

Score % 95% intervals are Wilson intervals; Elo 95% intervals are opening-cluster bootstrap percentile intervals (2000 resamples, seed 20261221).

## Pairwise score matrix (% from row model's perspective)

| Model | exp_hyb_h128_sf12 | clean_exp_hyb_h128_sf12 |
|---|---|---|
| exp_hyb_h128_sf12 | — | 50.0 |
| clean_exp_hyb_h128_sf12 | 50.0 | — |

## Statistical significance

- exp_hyb_h128_sf12 vs clean_exp_hyb_h128_sf12: 4 games, W-D-L 1-2-1, score 50.0%, Elo diff 0.0 [-190.8, 190.8], p=1.0000, p_holm=1.0000, significant=False, stronger=None

## Leaderboard interpretation

- clean_exp_hyb_h128_sf12 (CLEAN): rank 1, Elo 0.0 [-95.4, 95.4], score 50.0% (Wilson 95% [15.0, 85.0]), significantly beats: none; indistinguishable from: exp_hyb_h128_sf12
- exp_hyb_h128_sf12 (SUPERSEDED_PRE_FIX): rank 2, Elo 0.0 [-95.4, 95.4], score 50.0% (Wilson 95% [15.0, 85.0]), significantly beats: none; indistinguishable from: clean_exp_hyb_h128_sf12

## Adaptive extensions

Extended pairings: 0 of 1 (100 base games, +100 extension games when the pre-registered rule fires: score-diff CI includes 0, |Elo diff| < 35 or Elo CI width > 100).

| Pairing | A | B | Extended | Games | Reason |
|---|---|---|---|---|---|
| p01 | clean_exp_hyb_h128_sf12 | exp_hyb_h128_sf12 | None | 4/4 |  |

## Search fairness and cost

Every game used the same engine binary, UCI options ({'Hash': 64, 'Threads': 1}), time control and stopping policy. Per-model search cost:

| Model | Avg thinking ms/move | Avg nodes/move | Illegal | Crashes | Time forfeits |
|---|---|---|---|---|---|
| clean_exp_hyb_h128_sf12 | 802.9 | 867650 | 0 | 0 | 0 |
| exp_hyb_h128_sf12 | 794.9 | 841146 | 0 | 0 | 0 |

## Protocol audit

Passed: **False**; failures: openings_bank, preservation.

| Check | Result |
|---|---|
| tournament_completed | PASS |
| config_hash | PASS |
| openings_bank | FAIL |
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
| preservation | FAIL |

### Preservation

- `release/` digest: baseline `8ca6685ddb2fbf89f42b83e3c6cb1a14bbc676a9089c8b80030aeaf47614a9da` vs now `8ca6685ddb2fbf89f42b83e3c6cb1a14bbc676a9089c8b80030aeaf47614a9da`
- `backup/` digest: baseline `f735dcdeff4936449d46e6db3986760143ca724f7fa23402b0693af360847944` vs now `f735dcdeff4936449d46e6db3986760143ca724f7fa23402b0693af360847944`
- `artifacts/phase14/` (excluding all_vs_all*): baseline `489e5033342ae19222cabf2e40972117b4ecbec4ec8cf22ca72df185bf175167` vs now `26f03d62383d5e5d5607c3855e00636c7946f275edec6fac9db68578449c120b`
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

