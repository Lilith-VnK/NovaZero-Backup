# Legacy Maia series validation (Phase 13 remaining task)

Protocol: frozen revision A (`benchmarks/maia/MAIA_BENCHMARK_PROTOCOL.md`), 100 games/level, movetime 100 ms, max 120 plies, frozen 50-opening bank, seed 20261218, 5 Maia levels (1100-1500). Run into an isolated output directory `artifacts/phase13/h128_vs_h256_large_gauntlet/maia_legacy/results` via `artifacts/phase13/h128_vs_h256_large_gauntlet/maia_legacy/config_legacy.yaml` so the canonical Phase 13 results remain untouched.

| Series | Maia | W-D-L | Score % | Elo | 95% CI | White % | Black % |
|---|---:|---|---:|---:|---|---:|---:|
| phase1_classical | 1100 | 0-11-89 | 5.50 | -494.0 | [-643.4, -344.7] | 5.0 | 6.0 |
| phase1_classical | 1200 | 0-6-94 | 3.00 | -603.9 | [-803.5, -404.3] | 4.0 | 2.0 |
| phase1_classical | 1300 | 0-4-96 | 2.00 | -676.1 | [-919.3, -432.9] | 1.0 | 3.0 |
| phase1_classical | 1400 | 1-4-95 | 3.00 | -603.9 | [-803.5, -404.3] | 4.0 | 2.0 |
| phase1_classical | 1500 | 0-11-89 | 5.50 | -494.0 | [-643.4, -344.7] | 6.0 | 5.0 |
| phase5_official | 1100 | 2-8-90 | 6.00 | -478.0 | [-621.4, -334.6] | 7.0 | 5.0 |
| phase5_official | 1200 | 2-10-88 | 7.00 | -449.4 | [-582.8, -315.9] | 8.0 | 6.0 |
| phase5_official | 1300 | 0-8-92 | 4.00 | -552.1 | [-725.8, -378.3] | 5.0 | 3.0 |
| phase5_official | 1400 | 0-14-86 | 7.00 | -449.4 | [-582.8, -315.9] | 8.0 | 6.0 |
| phase5_official | 1500 | 1-9-90 | 5.50 | -494.0 | [-643.4, -344.7] | 5.0 | 6.0 |
| phase7_candidate | 1100 | 2-15-83 | 9.50 | -391.6 | [-507.7, -275.4] | 10.0 | 9.0 |
| phase7_candidate | 1200 | 3-6-91 | 6.00 | -478.0 | [-621.4, -334.6] | 7.0 | 5.0 |
| phase7_candidate | 1300 | 1-8-91 | 5.00 | -511.5 | [-667.7, -355.3] | 9.0 | 1.0 |
| phase7_candidate | 1400 | 3-12-85 | 9.00 | -401.9 | [-520.9, -282.9] | 8.0 | 10.0 |
| phase7_candidate | 1500 | 0-7-93 | 3.50 | -576.2 | [-761.5, -390.9] | 2.0 | 5.0 |

Existing canonical Phase 13 candidate series (unchanged, for reference):

| Series | Maia | W-D-L | Score % | Elo | 95% CI |
|---|---:|---|---:|---:|---|
| phase13_candidate | 1100 | 98-2-0 | 99.00 | +798.3 | [+456.1, +1140.5] |
| phase13_candidate | 1300 | 96-4-0 | 98.00 | +676.1 | [+432.9, +919.3] |
| phase13_candidate | 1500 | 89-10-1 | 94.00 | +478.0 | [+334.6, +621.4] |

Verification: 1500/1500 PGN games replay legally; issues=0; valid=True.
