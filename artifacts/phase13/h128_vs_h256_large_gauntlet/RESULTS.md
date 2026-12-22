# H128 vs H256 Large Gauntlet (Phase 13 continuation)

Protocol: `phase13_corrected_v1`, runner `experimental/phase13/tools/match_v2.py`, engine `experimental/phase13/engine/nz13` (SHA-256 `81bd03d6...`), candidates `exp_hyb_h128` (`exp_hyb_h128/nnue_hkp.nz13`) vs `exp_kb1_h256_e12` (`exp_kb1_h256_e12/nnue_hkp.nz13`), paired openings, balanced colors, max 200 plies, 0 forfeits/illegal moves/overruns.

## Verification of the existing 96 games

- Both existing 96-game matches (6000 and 12000 nodes) replay legally from PGN (96/96 and 96/96), all 192 transcripts per match show the correct EvalFile per side and identical `go nodes ...` limits, and every transcript bestmove matches the recorded moves.
- Raw records: H128 62 wins, 13 draws, H256 21 wins (score 71.35%). The request text listed draws=21 / H256 wins=13; that label is swapped relative to the raw records and PGNs.
- The reported +137.4 Elo (CI +68.6..+209.9) reproduces only with the runner's `profile_elo_ci` formula (W+D)/(W+L+2D), which counts draws twice in the denominator; standard score-based Elo from 71.35% is +158.5.
- A fresh 200-game rerun with the current binary `81bd03d6...` reproduced all 96 baseline games move-for-move (0 mismatches at both node budgets), so the 96 preserved games and the new games form one continuous condition (baseline records keep their `b192fede...` binary hash).

## 6,000 nodes (primary condition)

| Games | W-D-L (H128) | Score | Standard Elo | Paired bootstrap 95% CI | Paired z | Paired p | Pairs W/S/L |
|---:|---|---:|---:|---|---:|---:|---|
| 200 | 124-27-49 | 68.75% | +137.0 | [+86.9, +190.8] | +5.68 | 1.36e-08 | 43/24/8 |
| 400 | 244-53-103 | 67.62% | +128.0 | [+94.3, +164.1] | +7.89 | 2.97e-15 | 78/62/15 |
| 600 | 357-92-151 | 67.17% | +124.3 | [+98.1, +152.0] | +9.71 | 2.72e-22 | 109/97/20 |
| 800 | 476-118-206 | 66.88% | +122.0 | [+99.0, +145.1] | +11.20 | 4.1e-29 | 139/136/27 |
| 1000 | 600-148-252 | 67.40% | +126.2 | [+105.6, +146.4] | +13.03 | 8.18e-39 | 178/173/31 |

Color split at 1,000 games:

| H128 colour | Games | W-D-L | Score | Elo | Paired bootstrap 95% CI |
|---|---:|---|---:|---:|---|
| White | 500 | 298-75-127 | 67.10% | +123.8 | [+94.7, +154.7] |
| Black | 500 | 302-73-125 | 67.70% | +128.6 | [+99.2, +158.9] |

Opening families at 1,000 games (top 15 by pair count):

| Opening family | Pairs | Games | W-D-L | Score | Elo | Pairs W/S/L |
|---|---:|---:|---|---:|---:|---|
| 1.d4 d5 (Closed) | 52 | 104 | 63-13-28 | 66.8% | +121.7 | 16/20/3 |
| 1.e4 e5 (Open) | 47 | 94 | 62-12-20 | 72.3% | +167.0 | 21/12/2 |
| 1.d4 Nf6 (Indian) | 31 | 62 | 39-13-10 | 73.4% | +176.2 | 15/7/2 |
| 1.e4 d6 (Pirc) | 28 | 56 | 39-7-10 | 75.9% | +199.2 | 12/9/0 |
| 1.e4 e6 (French) | 25 | 50 | 31-4-15 | 66.0% | +115.2 | 8/12/1 |
| 1.d4 e6 | 18 | 36 | 22-5-9 | 68.1% | +131.4 | 6/7/0 |
| 1.d4 d6 | 17 | 34 | 15-4-15 | 50.0% | -0.0 | 3/6/4 |
| 1.e4 c5 (Sicilian) | 16 | 32 | 14-6-12 | 53.1% | +21.7 | 4/4/2 |
| 1.d3 e5 (Mieses/Kingside) | 14 | 28 | 20-3-5 | 76.8% | +207.8 | 7/6/0 |
| 1.d4 Nc6 | 14 | 28 | 18-6-4 | 75.0% | +190.8 | 6/3/1 |
| 1.e4 Nc6 | 14 | 28 | 14-5-9 | 58.9% | +62.7 | 4/6/1 |
| 1.Nc3 e5 (Dunst) | 13 | 26 | 17-7-2 | 78.8% | +228.6 | 5/3/0 |
| 1.e3 d5 (Colle-like) | 13 | 26 | 16-2-8 | 65.4% | +110.5 | 4/7/0 |
| other 1.Nc3 d6 | 11 | 22 | 14-8-0 | 81.8% | +261.3 | 5/2/0 |
| 1.Nf3 other | 10 | 20 | 11-6-3 | 70.0% | +147.2 | 2/4/0 |

## 12,000 nodes (separate condition)

| Games | W-D-L (H128) | Score | Standard Elo | Paired bootstrap 95% CI | Paired z | Paired p | Pairs W/S/L |
|---:|---|---:|---:|---|---:|---:|---|
| 200 | 125-31-44 | 70.25% | +149.3 | [+103.7, +197.9] | +6.93 | 4.32e-12 | 40/28/3 |
| 400 | 246-63-91 | 69.38% | +142.1 | [+109.5, +177.2] | +9.36 | 8e-21 | 75/59/9 |
| 600 | 359-98-143 | 68.00% | +130.9 | [+105.0, +159.1] | +10.42 | 2.06e-25 | 110/88/14 |
| 800 | 470-135-195 | 67.19% | +124.5 | [+101.4, +148.7] | +11.33 | 9.62e-30 | 143/121/23 |
| 1000 | 595-160-245 | 67.50% | +127.0 | [+106.8, +148.4] | +12.91 | 3.72e-38 | 180/155/31 |

Color split at 1,000 games:

| H128 colour | Games | W-D-L | Score | Elo | Paired bootstrap 95% CI |
|---|---:|---|---:|---:|---|
| White | 500 | 307-73-120 | 68.70% | +136.6 | [+106.0, +167.5] |
| Black | 500 | 288-87-125 | 66.30% | +117.6 | [+88.7, +147.2] |

Opening families at 1,000 games (top 15 by pair count):

| Opening family | Pairs | Games | W-D-L | Score | Elo | Pairs W/S/L |
|---|---:|---:|---|---:|---:|---|
| 1.d4 d5 (Closed) | 52 | 104 | 58-16-30 | 63.5% | +95.9 | 17/18/5 |
| 1.e4 e5 (Open) | 47 | 94 | 59-12-23 | 69.2% | +140.2 | 18/15/2 |
| 1.d4 Nf6 (Indian) | 31 | 62 | 41-7-14 | 71.8% | +162.1 | 12/11/1 |
| 1.e4 d6 (Pirc) | 28 | 56 | 42-5-9 | 79.5% | +235.1 | 18/3/2 |
| 1.e4 e6 (French) | 25 | 50 | 33-10-7 | 76.0% | +200.2 | 11/8/0 |
| 1.d4 e6 | 18 | 36 | 23-2-11 | 66.7% | +120.4 | 6/9/1 |
| 1.d4 d6 | 17 | 34 | 19-8-7 | 67.7% | +128.1 | 4/6/1 |
| 1.e4 c5 (Sicilian) | 16 | 32 | 22-4-6 | 75.0% | +190.8 | 7/4/1 |
| 1.d3 e5 (Mieses/Kingside) | 14 | 28 | 13-6-9 | 57.1% | +50.0 | 3/3/2 |
| 1.d4 Nc6 | 14 | 28 | 18-5-5 | 73.2% | +174.7 | 7/4/0 |
| 1.e4 Nc6 | 14 | 28 | 17-3-8 | 66.1% | +115.8 | 6/3/2 |
| 1.Nc3 e5 (Dunst) | 13 | 26 | 11-9-6 | 59.6% | +67.7 | 2/3/1 |
| 1.e3 d5 (Colle-like) | 13 | 26 | 15-7-4 | 71.2% | +156.8 | 4/2/0 |
| other 1.Nc3 d6 | 11 | 22 | 14-3-5 | 70.5% | +151.0 | 5/2/1 |
| 1.Nf3 other | 10 | 20 | 12-5-3 | 72.5% | +168.4 | 4/1/0 |

## Decision

- Primary condition verdict: **h128_significantly_stronger**; recommended candidate: **exp_hyb_h128** (recommendation only, no promotion performed; official release `release/NovaZero2_GMStyle/` untouched).
- 12,000-node condition: Elo +127.0, paired bootstrap CI [+106.8, +148.4], p=3.723e-38.

## Statistics notes

- Primary Elo is the standard score-based Elo `-400*log10(1/p - 1)` with `p=(W+0.5D)/N`.
- Confidence intervals and p-values use opening pairs as the independent unit (500 pairs at 1,000 games; 10,000-replicate paired bootstrap and paired z test on pair mean scores).
- Every (opening, color) pair is played once; fixed-node engines are deterministic, so no duplicate games exist.
- Opening bank: frozen `phase13_100` for the first 200 games (baseline 96 + 104 continuation); 400 additional legal openings generated with a fixed-seed deterministic sampler for games 201-1000 (`openings/openings_500.json`, validated with `match_v2.validate_openings`).
- Gauntlet verification: 2000/2000 raw stage games replay legally, all stage transcript/limit/model checks valid: True.

## Remaining Phase 13 validation task: legacy Maia series

Run into isolated output `artifacts/phase13/h128_vs_h256_large_gauntlet/maia_legacy/results` with the frozen protocol (100 games/level, movetime 100 ms, max 120 plies, 5 Maia levels 1100-1500). Verification: 1500/1500 PGN games replay legally, issues=0, valid=True. Full table: `MAIA_LEGACY_VALIDATION.md`.

| Series | Maia | W-D-L | Score % | Elo | 95% CI |
|---|---:|---|---:|---:|---|
| phase1_classical | 1100 | 0-11-89 | 5.50 | -494.0 | [-643.4, -344.7] |
| phase1_classical | 1200 | 0-6-94 | 3.00 | -603.9 | [-803.5, -404.3] |
| phase1_classical | 1300 | 0-4-96 | 2.00 | -676.1 | [-919.3, -432.9] |
| phase1_classical | 1400 | 1-4-95 | 3.00 | -603.9 | [-803.5, -404.3] |
| phase1_classical | 1500 | 0-11-89 | 5.50 | -494.0 | [-643.4, -344.7] |
| phase5_official | 1100 | 2-8-90 | 6.00 | -478.0 | [-621.4, -334.6] |
| phase5_official | 1200 | 2-10-88 | 7.00 | -449.4 | [-582.8, -315.9] |
| phase5_official | 1300 | 0-8-92 | 4.00 | -552.1 | [-725.8, -378.3] |
| phase5_official | 1400 | 0-14-86 | 7.00 | -449.4 | [-582.8, -315.9] |
| phase5_official | 1500 | 1-9-90 | 5.50 | -494.0 | [-643.4, -344.7] |
| phase7_candidate | 1100 | 2-15-83 | 9.50 | -391.6 | [-507.7, -275.4] |
| phase7_candidate | 1200 | 3-6-91 | 6.00 | -478.0 | [-621.4, -334.6] |
| phase7_candidate | 1300 | 1-8-91 | 5.00 | -511.5 | [-667.7, -355.3] |
| phase7_candidate | 1400 | 3-12-85 | 9.00 | -401.9 | [-520.9, -282.9] |
| phase7_candidate | 1500 | 0-7-93 | 3.50 | -576.2 | [-761.5, -390.9] |

All three historical engines score 2-9.5% against Maia 1100-1500, whereas the Phase 13 candidate `exp_hyb_h128` scored 99.0% / 98.0% / 94.0% vs Maia 1100 / 1300 / 1500.
