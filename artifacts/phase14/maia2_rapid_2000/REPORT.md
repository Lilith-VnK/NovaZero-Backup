# NovaZero Phase 14 vs Maia-2 Rapid 2000 — Benchmark Report

Generated: 2026-12-20T18:23:08.079013+00:00

## Executive summary

- **Strongest Phase 14 model against Maia-2 Rapid 2000:** `exp_hyb_h128_sf12` (superseded_pre_fix), score 95.5% (185W-12D-3L over 200 games), Elo estimate +531 (paired 95% CI +456 to +636).
- **Strongest clean Phase 14 model:** `clean_exp_hyb2_h128_sf12`, score 94.0%, Elo estimate +478 (paired 95% CI +413 to +564).
- **Clean pairwise distinctness:** `clean_exp_hyb2_h128_sf12` vs `clean_exp_hyb_h128_sf12`: score diff +0.2% (95% CI -3.2 to +3.8), p=0.8892, not distinguishable at 0.05; `clean_exp_hyb2_h128_sf12` vs `clean_exp_hyb_h128_sf12_wdl`: score diff +9.8% (95% CI +5.2 to +14.5), p=0.0001, statistically distinguishable; `clean_exp_hyb_h128_sf12` vs `clean_exp_hyb_h128_sf12_wdl`: score diff +9.5% (95% CI +4.8 to +14.5), p=0.0002, statistically distinguishable
- **Significant color imbalance (p<0.05, paired):** none.
- **Reliability:** 1800/1800 planned full games completed across 9 distinct checkpoints; protocol audit PASSED.
- **Promotion:** none performed. `release/NovaZero2_GMStyle/` and historical artifacts are unchanged.
- **Caveat:** Maia-2's conditioned rating 2000 is a human-likeness conditioning input, not a calibrated human Elo. 200 games per model is an initial benchmark and does not prove a 2000 human Elo.

## Protocol

- Maia-2 Rapid checkpoint `models/rapid_model.pt`, SHA256 `65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997`; conditioning elo_self=2000, elo_oppo=2000; official `maia2` 0.11.0 masked policy inference; deterministic argmax (temperature 0.0, seed 0); no search.
- Time control: 10+0 (600000 ms + 0 ms), both clocks enforced per move; NovaZero receives `go wtime <w> btime <b> winc 0 binc 0` each move.
- NovaZero time-management policy (identical for all candidates): runner sends UCI `stop` at `max(100 ms, remaining * 0.0015)`; moving that reaches/exceeds the remaining clock is recorded as a time forfeit. Per-move clocks are in `logs/per_move_clocks_*.csv`.
- Openings: 100 balanced, deterministic, legal mainlines in `openings/openings_100.json` (sha256 `0fe18959bb426b66b979330b0dcbb66f7fc06de8fed6ff6c1330765c23ec34e2`); each model plays each opening once as White and once as Black (paired color reversal), 200 games per model.
- Stages: smoke (2 openings, 4 games/model), screening (10 openings, 20 games/model), full (100 openings, 200 games/model). Full results are reported in `RESULTS.csv`; screening/smoke are in `analysis/RESULTS_screening.csv` and `analysis/RESULTS_smoke.csv`.
- Statistical method: primary metric score percentage; paired clustering by opening (color-reversed pair total), 95% percentile bootstrap over 10000 opening resamples (seed 20261220); two-sided paired z-test vs 50%; color imbalance from per-opening White-minus-Black differences.

## Full benchmark results (200 games per model)

| Rank | Model | Provenance | Games | W-D-L | Score % | White % | Black % | Elo vs Maia2 (95% CI, paired) | p vs 50% | Color diff % (p) | Forfeits/Illegal/Crashes | Avg s/game | Avg Nova ms |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| 1 | `exp_hyb_h128_sf12` | superseded_pre_fix | 200 | 185-12-3 | 95.5 | 96.0 | 95.0 | +531 (+456 .. +636) | 0.0000 | +1.0 (0.684) | 0/0/0 | 27.7 | 801 |
| 2 | `clean_exp_hyb2_h128_sf12` | clean_candidate | 200 | 179-18-3 | 94.0 | 94.5 | 93.5 | +478 (+413 .. +564) | 0.0000 | +1.0 (0.716) | 0/0/0 | 29.9 | 804 |
| 3 | `clean_exp_hyb_h128_sf12` | clean_candidate | 200 | 177-21-2 | 93.8 | 94.5 | 93.0 | +470 (+407 .. +552) | 0.0000 | +1.5 (0.565) | 0/0/0 | 52.5 | 821 |
| 4 | `exp_hyb_h128_sf12_wdl` | superseded_pre_fix | 200 | 159-33-8 | 87.8 | 88.5 | 87.0 | +342 (+288 .. +407) | 0.0000 | +1.5 (0.663) | 0/0/0 | 66.1 | 841 |
| 5 | `exp_hyb2_h128_sf12` | superseded_pre_fix | 200 | 153-38-9 | 86.0 | 88.0 | 84.0 | +315 (+260 .. +377) | 0.0000 | +4.0 (0.257) | 0/0/0 | 64.0 | 842 |
| 6 | `clean_exp_hyb_h128_sf12_wdl` | clean_candidate | 200 | 148-41-11 | 84.2 | 84.5 | 84.0 | +291 (+241 .. +350) | 0.0000 | +0.5 (0.899) | 0/0/0 | 99.9 | 870 |
| 7 | `exp_hyb2_h128_sf10` | superseded_pre_fix | 200 | 122-52-26 | 74.0 | 79.0 | 69.0 | +182 (+141 .. +228) | 0.0000 | +10.0 (0.053) | 0/0/0 | 101.4 | 871 |
| 8 | `smoke_hybrid` | smoke_test | 200 | 1-34-165 | 9.0 | 10.0 | 8.0 | -402 (-463 .. -350) | 0.0000 | +2.0 (0.506) | 0/0/0 | 47.6 | 718 |
| 9 | `smoke_hyb2` | smoke_test | 200 | 0-28-172 | 7.0 | 9.0 | 5.0 | -449 (-521 .. -397) | 0.0000 | +4.0 (0.128) | 0/0/0 | 48.3 | 727 |

## Screening results (20 games per model — preliminary, used for implementation checks only)

| Rank | Model | Provenance | Games | W-D-L | Score % | White % | Black % | Elo vs Maia2 (95% CI, paired) | p vs 50% | Color diff % (p) | Forfeits/Illegal/Crashes | Avg s/game | Avg Nova ms |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| 1 | `clean_exp_hyb_h128_sf12` | clean_candidate | 20 | 20-0-0 | 100.0 | 100.0 | 100.0 | +645 (+645 .. +645) | 0.0000 | +0.0 (1.000) | 0/0/0 | 25.1 | 806 |
| 2 | `exp_hyb_h128_sf12_wdl` | superseded_pre_fix | 20 | 19-1-0 | 97.5 | 95.0 | 100.0 | +636 (+436 .. +645) | 0.0000 | -5.0 (0.317) | 0/0/0 | 24.9 | 802 |
| 3 | `clean_exp_hyb_h128_sf12_wdl` | clean_candidate | 20 | 18-2-0 | 95.0 | 95.0 | 95.0 | +512 (+338 .. +645) | 0.0000 | +0.0 (1.000) | 0/0/0 | 31.1 | 808 |
| 4 | `clean_exp_hyb2_h128_sf12` | clean_candidate | 20 | 17-3-0 | 92.5 | 100.0 | 85.0 | +436 (+301 .. +645) | 0.0000 | +15.0 (0.050) | 0/0/0 | 27.0 | 788 |
| 5 | `exp_hyb2_h128_sf10` | superseded_pre_fix | 20 | 17-2-1 | 90.0 | 90.0 | 90.0 | +382 (+241 .. +645) | 0.0000 | +0.0 (1.000) | 0/0/0 | 28.1 | 771 |
| 6 | `exp_hyb2_h128_sf12` | superseded_pre_fix | 20 | 13-7-0 | 82.5 | 80.0 | 85.0 | +269 (+191 .. +382) | 0.0000 | -5.0 (0.718) | 0/0/0 | 29.4 | 800 |
| 7 | `exp_hyb_h128_sf12` | superseded_pre_fix | 20 | 14-4-2 | 80.0 | 95.0 | 65.0 | +241 (+127 .. +382) | 0.0000 | +30.0 (0.050) | 0/0/0 | 26.1 | 802 |
| 8 | `smoke_hyb2` | smoke_test | 20 | 1-6-13 | 20.0 | 20.0 | 20.0 | -241 (-382 .. -127) | 0.0000 | +0.0 (1.000) | 0/0/0 | 18.1 | 631 |
| 9 | `smoke_hybrid` | smoke_test | 20 | 0-3-17 | 7.5 | 10.0 | 5.0 | -436 (-645 .. -301) | 0.0000 | +5.0 (0.577) | 0/0/0 | 17.6 | 650 |

## Smoke results (4 games per model — protocol validation)

| Rank | Model | Provenance | Games | W-D-L | Score % | White % | Black % | Elo vs Maia2 (95% CI, paired) | p vs 50% | Color diff % (p) | Forfeits/Illegal/Crashes | Avg s/game | Avg Nova ms |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| 1 | `clean_exp_hyb2_h128_sf12` | clean_candidate | 4 | 4-0-0 | 100.0 | 100.0 | 100.0 | +382 (+382 .. +382) | 0.0000 | +0.0 (1.000) | 0/0/0 | 43.6 | 817 |
| 2 | `clean_exp_hyb_h128_sf12` | clean_candidate | 4 | 4-0-0 | 100.0 | 100.0 | 100.0 | +382 (+382 .. +382) | 0.0000 | +0.0 (1.000) | 0/0/0 | 29.1 | 785 |
| 3 | `clean_exp_hyb_h128_sf12_wdl` | clean_candidate | 4 | 4-0-0 | 100.0 | 100.0 | 100.0 | +382 (+382 .. +382) | 0.0000 | +0.0 (1.000) | 0/0/0 | 29.4 | 787 |
| 4 | `exp_hyb2_h128_sf12` | superseded_pre_fix | 4 | 4-0-0 | 100.0 | 100.0 | 100.0 | +382 (+382 .. +382) | 0.0000 | +0.0 (1.000) | 0/0/0 | 24.0 | 811 |
| 5 | `exp_hyb_h128_sf12` | superseded_pre_fix | 4 | 4-0-0 | 100.0 | 100.0 | 100.0 | +382 (+382 .. +382) | 0.0000 | +0.0 (1.000) | 0/0/0 | 23.0 | 821 |
| 6 | `exp_hyb_h128_sf12_wdl` | superseded_pre_fix | 4 | 4-0-0 | 100.0 | 100.0 | 100.0 | +382 (+382 .. +382) | 0.0000 | +0.0 (1.000) | 0/0/0 | 25.7 | 801 |
| 7 | `exp_hyb2_h128_sf10` | superseded_pre_fix | 4 | 3-1-0 | 87.5 | 75.0 | 100.0 | +338 (+191 .. +382) | 0.0027 | -25.0 (0.317) | 0/0/0 | 26.0 | 825 |
| 8 | `smoke_hyb2` | smoke_test | 4 | 0-1-3 | 12.5 | 0.0 | 25.0 | -338 (-382 .. -191) | 0.0027 | -25.0 (0.317) | 0/0/0 | 13.7 | 600 |
| 9 | `smoke_hybrid` | smoke_test | 4 | 0-0-4 | 0.0 | 0.0 | 0.0 | -382 (-382 .. -382) | 0.0000 | +0.0 (1.000) | 0/0/0 | 14.6 | 573 |

## Results by opening family (full benchmark)

| Model | Family | Games | Score % | W-D-L |
|---|---|---:|---:|---:|
| `clean_exp_hyb2_h128_sf12` | 1.d4 | 78 | 92.9 | 67-11-0 |
| `clean_exp_hyb2_h128_sf12` | 1.e4 | 110 | 94.5 | 101-6-3 |
| `clean_exp_hyb2_h128_sf12` | flank | 12 | 95.8 | 11-1-0 |
| `clean_exp_hyb_h128_sf12` | 1.d4 | 78 | 91.0 | 66-10-2 |
| `clean_exp_hyb_h128_sf12` | 1.e4 | 110 | 95.5 | 100-10-0 |
| `clean_exp_hyb_h128_sf12` | flank | 12 | 95.8 | 11-1-0 |
| `clean_exp_hyb_h128_sf12_wdl` | 1.d4 | 78 | 85.3 | 60-13-5 |
| `clean_exp_hyb_h128_sf12_wdl` | 1.e4 | 110 | 84.1 | 80-25-5 |
| `clean_exp_hyb_h128_sf12_wdl` | flank | 12 | 79.2 | 8-3-1 |
| `exp_hyb2_h128_sf10` | 1.d4 | 78 | 77.6 | 52-17-9 |
| `exp_hyb2_h128_sf10` | 1.e4 | 110 | 72.3 | 64-31-15 |
| `exp_hyb2_h128_sf10` | flank | 12 | 66.7 | 6-4-2 |
| `exp_hyb2_h128_sf12` | 1.d4 | 78 | 84.0 | 56-19-3 |
| `exp_hyb2_h128_sf12` | 1.e4 | 110 | 88.6 | 89-17-4 |
| `exp_hyb2_h128_sf12` | flank | 12 | 75.0 | 8-2-2 |
| `exp_hyb_h128_sf12` | 1.d4 | 78 | 96.8 | 74-3-1 |
| `exp_hyb_h128_sf12` | 1.e4 | 110 | 95.0 | 101-7-2 |
| `exp_hyb_h128_sf12` | flank | 12 | 91.7 | 10-2-0 |
| `exp_hyb_h128_sf12_wdl` | 1.d4 | 78 | 82.1 | 53-22-3 |
| `exp_hyb_h128_sf12_wdl` | 1.e4 | 110 | 91.4 | 95-11-4 |
| `exp_hyb_h128_sf12_wdl` | flank | 12 | 91.7 | 11-0-1 |
| `smoke_hyb2` | 1.d4 | 78 | 6.4 | 0-10-68 |
| `smoke_hyb2` | 1.e4 | 110 | 7.3 | 0-16-94 |
| `smoke_hyb2` | flank | 12 | 8.3 | 0-2-10 |
| `smoke_hybrid` | 1.d4 | 78 | 8.3 | 0-13-65 |
| `smoke_hybrid` | 1.e4 | 110 | 10.0 | 1-20-89 |
| `smoke_hybrid` | flank | 12 | 4.2 | 0-1-11 |

## Paired pairwise comparisons (full benchmark, model A minus model B)

Pairs are clustered over the same 100 openings and both colors; CI from bootstrap over openings.

| A | B | Games | A % | B % | Diff % (95% CI) | Elo diff est. | p | Distinguishable (0.05) |
|---|---|---:|---:|---:|---|---:|---:|---|
| `clean_exp_hyb2_h128_sf12` | `clean_exp_hyb_h128_sf12` | 200 | 94.0 | 93.8 | +0.2 (-3.2 .. +3.8) | +8 | 0.8892 | no |
| `clean_exp_hyb2_h128_sf12` | `clean_exp_hyb_h128_sf12_wdl` | 200 | 94.0 | 84.2 | +9.8 (+5.2 .. +14.5) | +187 | 0.0001 | yes |
| `clean_exp_hyb2_h128_sf12` | `exp_hyb2_h128_sf10` | 200 | 94.0 | 74.0 | +20.0 (+14.8 .. +25.2) | +296 | 0.0000 | yes |
| `clean_exp_hyb2_h128_sf12` | `exp_hyb2_h128_sf12` | 200 | 94.0 | 86.0 | +8.0 (+3.5 .. +12.8) | +163 | 0.0008 | yes |
| `clean_exp_hyb2_h128_sf12` | `exp_hyb_h128_sf12` | 200 | 94.0 | 95.5 | -1.5 (-5.0 .. +1.8) | -53 | 0.3871 | no |
| `clean_exp_hyb2_h128_sf12` | `exp_hyb_h128_sf12_wdl` | 200 | 94.0 | 87.8 | +6.2 (+1.8 .. +11.0) | +136 | 0.0083 | yes |
| `clean_exp_hyb2_h128_sf12` | `smoke_hyb2` | 200 | 94.0 | 7.0 | +87.0 (+83.8 .. +90.2) | +927 | 0.0000 | yes |
| `clean_exp_hyb2_h128_sf12` | `smoke_hybrid` | 200 | 94.0 | 9.0 | +85.0 (+81.2 .. +88.5) | +880 | 0.0000 | yes |
| `clean_exp_hyb_h128_sf12` | `clean_exp_hyb_h128_sf12_wdl` | 200 | 93.8 | 84.2 | +9.5 (+4.8 .. +14.5) | +179 | 0.0002 | yes |
| `clean_exp_hyb_h128_sf12` | `exp_hyb2_h128_sf10` | 200 | 93.8 | 74.0 | +19.8 (+14.8 .. +25.0) | +289 | 0.0000 | yes |
| `clean_exp_hyb_h128_sf12` | `exp_hyb2_h128_sf12` | 200 | 93.8 | 86.0 | +7.8 (+3.0 .. +12.5) | +155 | 0.0013 | yes |
| `clean_exp_hyb_h128_sf12` | `exp_hyb_h128_sf12` | 200 | 93.8 | 95.5 | -1.8 (-5.2 .. +1.8) | -60 | 0.3271 | no |
| `clean_exp_hyb_h128_sf12` | `exp_hyb_h128_sf12_wdl` | 200 | 93.8 | 87.8 | +6.0 (+2.0 .. +10.2) | +128 | 0.0062 | yes |
| `clean_exp_hyb_h128_sf12` | `smoke_hyb2` | 200 | 93.8 | 7.0 | +86.8 (+83.0 .. +90.2) | +920 | 0.0000 | yes |
| `clean_exp_hyb_h128_sf12` | `smoke_hybrid` | 200 | 93.8 | 9.0 | +84.8 (+81.0 .. +88.2) | +872 | 0.0000 | yes |
| `clean_exp_hyb_h128_sf12_wdl` | `exp_hyb2_h128_sf10` | 200 | 84.2 | 74.0 | +10.2 (+4.5 .. +16.0) | +110 | 0.0006 | yes |
| `clean_exp_hyb_h128_sf12_wdl` | `exp_hyb2_h128_sf12` | 200 | 84.2 | 86.0 | -1.8 (-7.5 .. +3.8) | -24 | 0.5451 | no |
| `clean_exp_hyb_h128_sf12_wdl` | `exp_hyb_h128_sf12` | 200 | 84.2 | 95.5 | -11.2 (-15.5 .. -7.0) | -239 | 0.0000 | yes |
| `clean_exp_hyb_h128_sf12_wdl` | `exp_hyb_h128_sf12_wdl` | 200 | 84.2 | 87.8 | -3.5 (-9.2 .. +2.5) | -51 | 0.2554 | no |
| `clean_exp_hyb_h128_sf12_wdl` | `smoke_hyb2` | 200 | 84.2 | 7.0 | +77.2 (+72.2 .. +81.8) | +741 | 0.0000 | yes |
| `clean_exp_hyb_h128_sf12_wdl` | `smoke_hybrid` | 200 | 84.2 | 9.0 | +75.2 (+70.2 .. +79.8) | +693 | 0.0000 | yes |
| `exp_hyb2_h128_sf10` | `exp_hyb2_h128_sf12` | 200 | 74.0 | 86.0 | -12.0 (-18.8 .. -5.0) | -134 | 0.0005 | yes |
| `exp_hyb2_h128_sf10` | `exp_hyb_h128_sf12` | 200 | 74.0 | 95.5 | -21.5 (-26.8 .. -16.2) | -349 | 0.0000 | yes |
| `exp_hyb2_h128_sf10` | `exp_hyb_h128_sf12_wdl` | 200 | 74.0 | 87.8 | -13.8 (-19.8 .. -7.8) | -160 | 0.0000 | yes |
| `exp_hyb2_h128_sf10` | `smoke_hyb2` | 200 | 74.0 | 7.0 | +67.0 (+61.5 .. +72.2) | +631 | 0.0000 | yes |
| `exp_hyb2_h128_sf10` | `smoke_hybrid` | 200 | 74.0 | 9.0 | +65.0 (+59.8 .. +70.2) | +584 | 0.0000 | yes |
| `exp_hyb2_h128_sf12` | `exp_hyb_h128_sf12` | 200 | 86.0 | 95.5 | -9.5 (-14.2 .. -5.0) | -215 | 0.0000 | yes |
| `exp_hyb2_h128_sf12` | `exp_hyb_h128_sf12_wdl` | 200 | 86.0 | 87.8 | -1.8 (-7.0 .. +3.8) | -27 | 0.5358 | no |
| `exp_hyb2_h128_sf12` | `smoke_hyb2` | 200 | 86.0 | 7.0 | +79.0 (+74.2 .. +83.5) | +765 | 0.0000 | yes |
| `exp_hyb2_h128_sf12` | `smoke_hybrid` | 200 | 86.0 | 9.0 | +77.0 (+72.0 .. +81.8) | +717 | 0.0000 | yes |
| `exp_hyb_h128_sf12` | `exp_hyb_h128_sf12_wdl` | 200 | 95.5 | 87.8 | +7.8 (+3.5 .. +12.0) | +189 | 0.0005 | yes |
| `exp_hyb_h128_sf12` | `smoke_hyb2` | 200 | 95.5 | 7.0 | +88.5 (+85.2 .. +91.5) | +980 | 0.0000 | yes |
| `exp_hyb_h128_sf12` | `smoke_hybrid` | 200 | 95.5 | 9.0 | +86.5 (+83.2 .. +89.5) | +933 | 0.0000 | yes |
| `exp_hyb_h128_sf12_wdl` | `smoke_hyb2` | 200 | 87.8 | 7.0 | +80.8 (+76.0 .. +85.0) | +791 | 0.0000 | yes |
| `exp_hyb_h128_sf12_wdl` | `smoke_hybrid` | 200 | 87.8 | 9.0 | +78.8 (+74.5 .. +82.8) | +744 | 0.0000 | yes |
| `smoke_hyb2` | `smoke_hybrid` | 200 | 7.0 | 9.0 | -2.0 (-5.5 .. +1.5) | -47 | 0.2572 | no |

## Model inventory and provenance

| Model ID | Class | Arch | SHA256 | Size (bytes) | Train source | TRAIN SHA256 | Loads | Eval probe vs Python |
|---|---|---|---|---:|---|---|---|---|
| `clean_exp_hyb2_h128_sf12` | clean_candidate | hyb2 | `879b489f0112cd25baa3b87a874f80ab7a0a1d440cde6b2039ce8b47beb7ccdf` | 7193376 | artifacts/phase14/datasets/sf12_wdl/train.npz | `5e63e8e7f3142bb01ed10faac6ac3e7e986b8a463b69248215cb89115926389b` | True | 54 vs 53.71 (True) |
| `clean_exp_hyb_h128_sf12` | clean_candidate | hybrid | `137d02c662c1e306d4497ceef167428b98564beb82cf4216bdf167f54428d93a` | 901920 | artifacts/phase14/datasets/sf12_wdl/train.npz | `5e63e8e7f3142bb01ed10faac6ac3e7e986b8a463b69248215cb89115926389b` | True | 56 vs 56.05 (True) |
| `clean_exp_hyb_h128_sf12_wdl` | clean_candidate | hybrid | `24b15536d0fa5246078bf2127ef176c95447f6c7d06ded9852e53e3a283c8b12` | 901920 | artifacts/phase14/datasets/sf12_wdl/train.npz | `5e63e8e7f3142bb01ed10faac6ac3e7e986b8a463b69248215cb89115926389b` | True | 51 vs 50.73 (True) |
| `exp_hyb2_h128_sf10` | superseded_pre_fix | hyb2 | `599ffd18a5c4ee249dc8a673a90f1b310243ebabbc8490311976a47100713713` | 7193376 | artifacts/phase13/datasets/expanded_sf10/train.npz | `2bac6c6e39d9fec9ad2215b028249eb9d4e5dd52a534c9e5f9e0f6c7d0949414` | True | 52 vs 51.51 (True) |
| `exp_hyb2_h128_sf12` | superseded_pre_fix | hyb2 | `9c593e09784347cd5dcae89d90e750fedb3c817b6a94701db998175c67383fb5` | 7193376 | artifacts/phase14/datasets/sf12_wdl/train.npz | `5e63e8e7f3142bb01ed10faac6ac3e7e986b8a463b69248215cb89115926389b` | True | 40 vs 40.24 (True) |
| `exp_hyb_h128_sf12` | superseded_pre_fix | hybrid | `9ccb937e65cc5d44a6348b56b96d0ccce2fd0cf8384f962d3b628d8c401baeba` | 901920 | artifacts/phase14/datasets/sf12_wdl/train.npz | `fbd4efc2156fd8ca2ea9c5a5eb2c4e7761ec2df20b15e3e7e5929e47e6a8fda3` | True | 41 vs 40.82 (True) |
| `exp_hyb_h128_sf12_wdl` | superseded_pre_fix | hybrid | `d51513e4eb23d479e93ed9370616129561ab52a8a4e3935559bbee71e8f5351a` | 901920 | artifacts/phase14/datasets/sf12_wdl/train.npz | `fbd4efc2156fd8ca2ea9c5a5eb2c4e7761ec2df20b15e3e7e5929e47e6a8fda3` | True | 49 vs 49.34 (True) |
| `smoke_hyb2` | smoke_test | hyb2 | `422999065bf1a0a96d5fb98d8d20045976adaa4470b5d6a90c1e9efbad20de57` | 3592608 | artifacts/phase13/datasets/expanded_sf10/train.npz | `2bac6c6e39d9fec9ad2215b028249eb9d4e5dd52a534c9e5f9e0f6c7d0949414` | True | 13 vs 13.49 (True) |
| `smoke_hybrid` | smoke_test | hybrid | `5204fa858ea87f987000b8a2fdee76bf45c0be1ad44abba4b8e67eda7edc4e9e` | 446880 | artifacts/phase13/datasets/expanded_sf10/train.npz | `2bac6c6e39d9fec9ad2215b028249eb9d4e5dd52a534c9e5f9e0f6c7d0949414` | True | 3 vs 3.32 (True) |

Provenance limits: `superseded_pre_fix` models come from `artifacts/phase14/models/` (pre-fix relabeled/corrupted dataset or expanded_sf10); `smoke_test` models are 8000-row smoke Training runs. They are benchmarked and labelled but must not be confused with clean candidates in `artifacts/phase14/models_clean/`.

## Final decision (as requested)

1. **Strongest Phase 14 model vs Maia-2 Rapid 2000:** `exp_hyb_h128_sf12` (superseded_pre_fix).
2. **Strongest clean Phase 14 model:** `clean_exp_hyb2_h128_sf12`.
3. **Statistically distinguishable leading models:** `clean_exp_hyb2_h128_sf12` vs `exp_hyb_h128_sf12`: -1.5% p=0.3871 -> not distinguishable. Full pairwise table above; with 9 models, multiple-comparison caution applies.
4. **Significant color imbalance:** none at p<0.05 (paired color-difference test per model in `RESULTS.csv`).
5. **Reliable enough for a larger benchmark:** yes — all eligible models completed the fixed 200-game protocol and audit passed; CIs width reflects the 200-game sample.
6. **Models that failed to load or complete:** none failed to load; all 9 evaluable distinct models completed 200 games.
7. **Technical weaknesses revealed:** terminations={"checkmate": 1523, "fivefold_repetition": 239, "insufficient_material": 8, "stalemate": 30}; time forfeits=0, illegal moves=0, crashes=0. Review `analysis/results_by_opening.csv` for opening-specific losses and `logs/per_move_clocks_full.csv` for clock usage; NovaZero used ~28.1 s of its 600 s clock on average per game under the fixed soft-budget policy.

## Artifacts

- `CONFIG.yaml` — frozen benchmark configuration and environment versions.
- `MODEL_INVENTORY.csv`, `MODEL_SHA256.txt`, `MAIA2_SHA256.txt` — model and Maia-2 inventory/hashes.
- `openings/openings_100.json`, `openings/openings_100.txt` — opening suite.
- `logs/engine_loading_verification.jsonl`, `logs/engine_game_verification_*.jsonl` — engine model loading identity checks.
- `raw/{smoke,screening,full}_results.csv` — raw per-game results; `logs/per_game_logs_*.jsonl` — per-game logs; `logs/per_move_clocks_*.csv` — per-move clock logs.
- `pgn/{smoke,screening,full}_<model>.pgn` — full PGN files.
- `RESULTS.csv` — full 200-game statistics per model; `analysis/RESULTS_screening.csv`, `analysis/RESULTS_smoke.csv`, `analysis/pairwise_comparisons.csv`, `analysis/results_by_opening.csv`, `analysis/results_by_opening_family.csv`, `analysis/audit.json`.
- `AUDIT.md` — protocol and fairness audit; `REPORT.md` — this report.

## Reproduce

```bash
python3 artifacts/phase14/maia2_rapid_2000/code/maia2_prepare.py
python3 artifacts/phase14/maia2_rapid_2000/code/maia2_bench.py --stage smoke --workers 16
python3 artifacts/phase14/maia2_rapid_2000/code/maia2_bench.py --stage screening --workers 16
python3 artifacts/phase14/maia2_rapid_2000/code/maia2_bench.py --stage full --workers 16
python3 artifacts/phase14/maia2_rapid_2000/code/maia2_analyze.py
```

