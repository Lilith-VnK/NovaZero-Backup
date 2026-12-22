# NovaZero Architecture

This document describes the engine that ships as the official stable release
`release/NovaZero4_GMStyle/` (v4.0.0). Every component below is present in the production
source files, primarily:

- `experimental/phase15/engine/board.hpp`
- `experimental/phase15/engine/nnue.hpp`
- `experimental/phase15/engine/search.hpp`
- `experimental/phase15/engine/uci.cpp`
- `release/NovaZero4_GMStyle/NovaZero4_GMStyle` (UCI launcher)
- `release/NovaZero4_GMStyle/tools/verify_release.py` (release verifier)

The production binary `release/NovaZero4_GMStyle/engine/nz15` is compiled directly from
those four C++17 sources. No code from other chess engines is copied; the project's
license audit records the provenance of external tools and data
(`release/NovaZero4_GMStyle/LICENSE_AUDIT.md`).

## Component map

```mermaid
flowchart LR
    GUI[Chess GUI / test harness] --> L[NovaZero4_GMStyle launcher<br/>SHA-256 check, env, identity]
    L --> U[uci.cpp<br/>UCI protocol]
    U --> S[search.hpp<br/>alpha-beta / PVS]
    S --> B[board.hpp<br/>bitboards, movegen, make/unmake, SEE]
    S --> N[nnue.hpp<br/>NZ15NNU1 loader + incremental accumulators]
    S --> T[Transposition table]
    M[weights/nnue_phase15_e3_shared_mirror_h128.nz15] --> L
    M --> N
```

The launcher is a thin Python 3 process. It verifies the engine and model SHA-256
hashes against `config/runtime.json`, sets `NZ15_EVALFILE`, starts `engine/nz15`, passes
UCI traffic through, and rewrites the identity lines so that a GUI sees
`id name NovaZero4_GMStyle` with stable-release metadata. The engine itself performs all
search and evaluation.

## Board representation and move generation

`board.hpp` implements a bitboard position:

- `Position` stores twelve piece bitboards (`by_type[2][7]`), occupancy bitboards
  (`occ[2]`, `all`), side to move, castling rights, en-passant square, halfmove clock,
  a 64-square piece array, and a Zobrist key.
- Attack tables for knights, kings, and pawns are precomputed at startup. Sliding piece
  attacks are generated with ray loops over occupancy bitboards (`bishop_attacks`,
  `rook_attacks`).
- `generate_moves` produces legal move lists for pawns (pushes, double pushes,
  captures, en passant, promotions), knights, bishops, rooks, queens, kings, and
  castling, filtering moves that leave the king in check.
- `make` / `unmake` update the position incrementally, maintain Zobrist hashes and the
  repetition key stack (`pos_keys`), and can emit an accumulator delta for NNUE.
- Repetition and insufficient-material detection are implemented on `Position`.
- Static exchange evaluation (`see`) is computed by `least_valuable_attacker`.

Perft is exposed over UCI (`perft <depth>`) and is part of the release verifier
(start position and Kiwipete).

## NNUE representation and inference

The model format is `NZ15NNU1`. The header stores a format version, input size, hidden
widths, output scale, activation id, and layout id. The production model is:

| Field | Value |
|---|---|
| Header | `NZ15NNU1` |
| Inputs | 864 |
| Hidden layers | H128 / H2=32 |
| Activation | ReLU (`act=0`) |
| Layout | `shared_mirror` (`layout=2`) |
| Output scale | 100 cp |
| Parameters | 114,881 |
| File size | 459,560 bytes |

### Shared-mirror input layout

For each perspective (white and black), the feature index is computed by
`shared_base_feature` in `nnue.hpp`:

1. A piece is encoded relative to the perspective side (`own` or `opponent`) and piece
   type (6 types), giving a 12-piece × 64-square table = 768 features.
2. Eight extra king-region interaction features (king bucket × piece-type) add 96
   features, for 864 shared inputs in total.
3. With horizontal mirroring (`layout=2`), the perspective king's file is examined in
   the perspective-normalized coordinates. When the king is on files e–h, all piece
   squares are mirrored horizontally (`sq ^= 7`). This halves the distinct king-side
   positions the network must learn while keeping one shared weight table for both
   colours.

Both perspectives feed the same 864-row weight table. The 96 king-interaction
features use the 8 king buckets defined in `king_bucket()`: the perspective king's
file is mirrored to a–d and split by rank half (rows 0–3 and 4–7), giving
`8 buckets × 12 piece codes = 96` features.

### Accumulator and forward pass

Each side maintains a hidden-layer accumulator (`acc[ply][persp][H]`). `acc_refresh`
builds an accumulator from scratch by summing the embedding rows of all active
features; `acc_delta` updates it incrementally as `make` / `unmake` apply an
`AccDelta`. At evaluation time the network computes:

```
h1[j] = activate(acc_persp[j])                 for each perspective
out   = w2 · activate(fc1(h1) + b1) + b2
```

with `out` scaled by `out_scale` and rounded to centipawns. ReLU is used in the
production model; the engine also loads legacy Phase 13/14 layouts and CReLU/SCReLU
models for compatibility with earlier artifacts.

The production binary is built with `-march=x86-64-v3`, so AVX2 and FMA intrinsics are
available in `nnue_add_row` and the forward pass. The architectural facts above do not
by themselves imply strength gains; the measured effect of shared-mirror features is
reported in [`docs/novazero/BENCHMARKS.md`](BENCHMARKS.md).

## Search

`search.hpp` implements a deterministic alpha-beta negamax search with an iterative
deepening root driver:

- Principal Variation Search (PVS) with zero-window re-searches.
- Transposition table keyed by the 64-bit Zobrist key, storing depth, score, bound
  flag, best move, and static eval.
- Aspiration windows (`AspDelta=20`) around the previous iteration score.
- Late Move Reductions (LMR) with separate parameters for PV and history-adjusted
  moves; the reduction table is rebuilt when tuning options change.
- Null Move Pruning (NMP) with adaptive reduction (`NMPRBase`, `NMPRDiv`).
- Futility pruning and reverse futility pruning (RFP) with configurable margins.
- Late move pruning (LMP), SEE-based pruning, and delta pruning in quiescence.
- Move ordering: transposition-table move, captures by SEE/static exchange, killers,
  countermove (Phase 15 fix, enabled by default through UCI option `CounterMove`),
  and history tables.
- Quiescence search over captures and promotions with stand-pat cutoff.
- Check extension and mate-distance handling; draws by repetition, fifty-move rule,
  and insufficient material.

Default tuning values are declared in `SearchParams` in `search.hpp` and are also
exposed as UCI spin options (see [`README.md`](../../README.md#configuration-and-uci-options)).
The 6000-node matches in Phase 15 used the same defaults on both sides.

## UCI protocol

`uci.cpp` implements the UCI subset used by the release verifier and supported GUIs:

- `uci`, `isready`, `setoption`, `ucinewgame`, `position`, `go`, `stop`, `quit`
- Diagnostic commands `eval`, `perft`, and `d`

Supported `go` parameters include `depth`, `nodes`, `movetime`, `wtime`, `btime`,
`winc`, `binc`, `movestogo`, `infinite`, and `searchmoves`. The engine identity is
`NovaZero15-Experimental` internally; the release launcher replaces it with
`id name NovaZero4_GMStyle` and adds stable-release identity lines.

## Release and verification architecture

`release/NovaZero4_GMStyle/` is self-contained:

- `NovaZero4_GMStyle` launcher + `config/runtime.json`
- `engine/nz15`, `weights/nnue_phase15_e3_shared_mirror_h128.nz15`
- `manifest.json` (schema `novazero_release_manifest_v3`), `checksums.sha256`
- `MODEL_CARD.md`, `BUILD_INFO.md`, `LICENSE_AUDIT.md`, `README.md`
- `tools/verify_release.py`

The verifier checks file presence and SHA-256 hashes, model/runtime-config consistency,
the stable registry, preservation of `release/NovaZero3_GMStyle/`, UCI handshake and
identity through the launcher, direct engine model loading, perft counts, legal-move
eval/search behavior, and complete self-play games. See
[`docs/novazero/RELEASES.md`](RELEASES.md) for the promotion and rollback procedure.
