# Phase 11 dataset research

## Existing corpus audit

`artifacts/phase6/union_v3` is the frozen supervised corpus inherited from
Phases 5-9. Phase 11 audit (`artifacts/phase11/audit.json`) confirms:

- train: 407,451 positions from 7,372 games (median 51 rows/game, p90 100, max
  136), 0 duplicate FEN rows, domain split 168,737 / 238,714, side split
  203,227 / 204,224;
- validation: 18,871 positions from 328 games (median 52 rows/game), 9 duplicate
  FEN rows, 7,117 / 11,754 domains, 9,415 / 9,456 sides;
- frozen GM test files are separate (`data_gm_v4/test.npz`: 7,064 positions;
  `gm_broadcast_v3/test.npz`: 7,774 positions) and are never used for training.

Because consecutive positions within one game are highly correlated, raw row
weights over-represent long games/tactical sequences. Phase 11 added a derived
split builder (`novazero/phase11_data.py`) with an even per-game cap.

## Derived split: union_v3_cap32

| Property | Source train | Derived cap32 train |
|---|---:|---:|
| Rows | 407,451 | 215,789 (52.96%) |
| Games | 7,372 | 7,372 |
| Median rows/game | 51 | 32 |
| Duplicate FEN rows | 0 | 0 |
| Train/val game-hash overlap | — | 0 |
| Val split | frozen union_v3/val | exact copied file |

Selection uses deterministic evenly spaced indices per `game_hash`, preserving
both game start and end positions. The source files are read-only. The validation
split is unchanged so comparisons use the same frozen evaluation set.

## GM data quality / acquisition requirements

The directive encourages expanding beyond classical GM-vs-GM games (rapid, blitz,
bullet) with verified identities and licensing. This run did **not** perform a
large external download; the available network allowlist and CPU-only host were
used for local frozen data and public source verification. The required pipeline
for future acquisition is implemented/planned as follows:

1. Record source URL, license/terms, download date, checksum, and redistribution
   permission for every dataset; keep provenance manifests committed beside
   derived data.
2. Verify player identity and title/rating at game time from a reputable metadata
   source rather than filenames; filter to verified GM-vs-GM games where possible,
   and stratify time controls (classical/rapid/blitz) explicitly.
3. Validate PGN legality/integrity: parse all moves, reject corrupted/incomplete
   games, detect duplicates by normalized PGN/position hash, record tournament and
   temporal metadata.
4. Split by game hash with temporal holdout where dates exist; never split
   positions from the same game across train/val/test. Preserve a frozen sealed
   evaluation set and never tune on it.
5. Audit quality/diversity: opening, tactical/positional, endgame share, temporal
   coverage, player overlap, and per-game row density.
6. Label supervision type explicitly: human GM, engine-generated, self-play, and
   synthetic/augmented must remain separate in configs and reports. Engine labels
   must never be presented as human GM decisions.

## Recommendation

Keep `union_v3` as the historical frozen baseline; use `union_v3_cap32` for
density-controlled experiments; acquire new verified GM data only with recorded
licensing/provenance and game/temporal split protections. The current cap32
training shows a small validation CE cost (1.1548 vs 1.1317) and 6000-node match
screens of +43.7 ± 37.1 style-on / +29.0 ± 44.8 objective-only (below full-data
shared_draw05's +58.5), so future data work should prioritize both more games and
balanced per-game sampling rather than merely capping existing rows.
