# Phase 10 — Dataset research

Date: 2026-12-19. Evidence: `artifacts/phase10/audit.json` (provenance, leakage,
endgame share), `artifacts/phase10/dataset_structure.json` (per-game density,
repetition, openings, ply).

## Sources and licensing

| Dataset | Source | License | Verified |
|---|---|---|---|
| `gm_broadcast_v3`, `gm_broadcast_v4` | Lichess tournament broadcasts | CC-BY-SA-4.0 | manifest + 44,638 audited GM-vs-GM games, 43,742 valid PGNs; v4 manifest: 3,719 games, 837 unique players, 0 duplicate game hashes |
| `data_gm_v4` | Lichess standard games (`Lichess/standard-chess-games`, HF revision `de4e636eddf568a9394cc01fb0b9e1da04a6babf`) | CC0-1.0 | 4 parquet shards hashed in manifest |
| `union_v3` | union of `data_gm_v4` (domain 0) + `gm_broadcast_v3` (domain 1) | inherits above | revision `nova-union-v3`, hashes in audit |

Additional public candidates surveyed (not downloaded in this phase): PGN Mentor
(https://www.pgnmentor.com/), TWIC (https://theweekinchess.com/), FIDE rating/title
history (https://ratings.fide.com/), Lichess database dumps
(https://database.lichess.org/, CC0). Any new source must pass the same manifest,
license and game-hash checks before training use.

## Dataset table (measured)

| Split | Rows | Games | Rows/game mean (max) | Consecutive ply rows | Draw labels | Material <= 22 (endgame) | Mean ply |
|---|---:|---:|---:|---:|---:|---:|---:|
| union_v3 train | 407,451 | 7,372 | 55.27 (136) | 97.5% | 24.66% | 9.09% | 45.8 |
| union_v3 val | 18,871 | 328 | 57.53 (137) | 97.7% | 30.98% | 11.49% | 46.3 |
| gm_broadcast_v4 train | 267,630 | 3,446 | 77.66 (139) | 97.8% | 31.02% | 14.4% | - |
| gm_broadcast_v4 val | 12,272 | 156 | 78.67 (137) | 97.6% | 34.56% | 14.3% | - |
| gm_broadcast_v4 test | 9,027 | 117 | 77.15 (133) | 97.7% | 33.53% | 14.4% | - |
| data_gm_v4 train | 169,057 | 4,184 | 40.41 (59) | 97.7% | 7.46% | 0.94% | 31.1 |
| data_gm_v4 test | 7,064 | 176 | 40.14 (59) | 97.6% | 5.55% | 0.71% | 30.7 |

(Exact values in `artifacts/phase10/dataset_structure.json` and `audit.json`.)

## Postmortem correction

Phase 9 stated that `union_v3` was about 0.9% endgame positions. That number is the
share of `data_gm_v4` / v4_test (`0.94%` train, `0.71%` test). `union_v3` itself has
9.06% train and 11.49% val positions with material <= 22, and `gm_broadcast_v4` is
about 14.4% endgame. The binding endgame gap is therefore not a 0.9% scarcity in the
union data; it is (a) the small absolute number of distinct endgame games/positions
and (b) the distribution mismatch between v4 (decisive-heavy, 0.9% endgame) and
broadcast GM data (draw-rich, 14% endgame). Endgame CE regressing on v4 while GM
endgame evaluation differs is consistent with this split mismatch.

## Leakage audit

- `union_v3` train vs val: game-hash overlap 0; placement overlap 9 rows, all opening
  transpositions (0 full-game leakage).
- `data_gm_v4` test vs union train: game-hash overlap 0; 5 placement overlaps.
- `gm_broadcast_v4` test vs union train: game-hash overlap 0; 5 placement overlaps.
- Duplicate placements inside `union_v3` train are only 0.25% globally.
- Splits are game-disjoint, and repeated positions inside one game are 0.03-0.05%.

## Structural findings that affect training

1. **Dense consecutive-ply sampling.** Nearly every row has a row from the same game
   at ply-1; a game contributes ~40-78 rows. Minibatch gradients are dominated by a
   few thousand game trajectories, not 400k independent positions. Recommended:
   game-level sampling/stride, or per-game sample weights, and report effective
   sample size.
2. **Opening duplication.** Consecutive rows share openings and early moves; opening
   diversity is bounded by the 7,372 games in the union train split. Balanced sampling
   by opening (ECO/first-6-ply hash) should be evaluated against plain row sampling.
3. **Draw-rich vs decisive-heavy domains.** union draws 24.7% train / 31.0% val;
   gm_broadcast v4 ~31-35%; data_gm_v4 ~5.6-7.5%. Uniform row sampling plus uniform
   class weights therefore over-predicts draws on v4 and under-predicts them on GM data;
   E10-1 shows temperature alone cannot fix both.
4. **Time-control and title metadata.** Broadcast manifests record game-level headers,
   but the position NPZ files do not store player title-at-date or time-control class,
   so per-time-control conditioning cannot be trained without re-extracting from PGNs.
   The pipeline should preserve these fields at extraction time in future versions.

## Data-quality rules to keep

- Verify player identities/titles against a dated source before calling a game
  GM-vs-GM; broadcast-rated games with a GM title are stronger evidence than
  unrated Lichess games.
- Never let two positions from the same game appear in different splits; never
  duplicate positions across split boundaries.
- Record dataset version, source URLs, license, file hashes, row/game counts and
  filter counts in the manifest.
- Do not use Maia weights or outputs in any dataset or training objective; Maia is an
  opponent-only evaluation reference.
