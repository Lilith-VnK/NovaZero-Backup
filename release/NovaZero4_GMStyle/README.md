# NovaZero4_GMStyle

Stable official NovaZero release. This is the primary serving release and its default model is
the verified Phase 15 candidate `phase15_e3` (shared-mirror NNUE, ReLU, H128/H2=32, 114,881
parameters, `NZ15NNU1` model format).

- Release: `NovaZero4_GMStyle` (version `4.0.0`)
- Phase: Phase 15 (`phase15_e3`)
- Model: `weights/nnue_phase15_e3_shared_mirror_h128.nz15`
  - SHA-256: `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3`
- Engine: `engine/nz15`
  - SHA-256: `1b8a5594ccbd582c1ab7942474b6d1962e36837fb5600159a614416686b08623`
- Launcher: `./NovaZero4_GMStyle` (relative paths only; resolves its own directory)
- Runtime config: `config/runtime.json`
- Verification: `python3 release/NovaZero4_GMStyle/tools/verify_release.py --report reports/phase15_stable_promotion/runtime_verification.json`

## Usage

Connect a UCI-compatible chess GUI (or your own driver) to the launcher:

```text
release/NovaZero4_GMStyle/NovaZero4_GMStyle
```

The launcher verifies the engine and model SHA-256 hashes, starts `engine/nz15` with the
release model via `NZ15_EVALFILE`, and reports:

```text
id name NovaZero4_GMStyle
id author NovaZero Phase 15
```

Example UCI session:

```text
uci
isready
ucinewgame
position startpos
go depth 12
quit
```

## Supported UCI options

| Option | Type | Default | Range | Notes |
|---|---|---|---|---|
| `Hash` | spin | 64 MB | 1-4096 | Transposition table size in MB. |
| `Threads` | spin | 1 | 1-1 | Single-threaded; values above 1 are clamped. |
| `EvalFile` | string | release model path | — | Path to an `NZ15NNU1` model (or a legacy model the binary can load). |
| `CounterMove` | spin | 1 | 0-1 | Counter-move history bonus (Phase 15 fix; see `docs/novazero/ARCHITECTURE.md`). |
| Search tuning spins | spin | see `uci` output | see `uci` output | `LMRBase`, `LMRDiv`, pruning margins, aspiration delta and history limits. |

The launcher sets the stable model automatically; you do not need to send `setoption name EvalFile`
unless you intentionally want to load another compatible model.

## Requirements

- Linux x86-64 with AVX2 and FMA (`-march=x86-64-v3` build; no AVX-512 instructions).
- Python 3.10+ to run the launcher and `tools/verify_release.py`.
- About 1 MB for the release files plus transposition-table memory configured by `Hash`
  (64 MB default).

## Files

| File | Purpose |
|---|---|
| `NovaZero4_GMStyle` | Production UCI launcher with SHA-256 checks. |
| `engine/nz15` | Production engine binary built from `experimental/phase15/engine/`. |
| `weights/nnue_phase15_e3_shared_mirror_h128.nz15` | Exact `phase15_e3` `NZ15NNU1` model checkpoint. |
| `config/runtime.json` | Stable runtime configuration (hashes, identity lines, defaults). |
| `manifest.json` | Release manifest with file hashes and verification summary. |
| `checksums.sha256` | SHA-256 checksums for every file in this directory except `manifest.json`. |
| `MODEL_CARD.md` | Model architecture, metrics and training configuration for `phase15_e3`. |
| `BUILD_INFO.md` | Compiler, flags, SIMD verification and build provenance. |
| `LICENSE_AUDIT.md` | Provenance and licensing notes. |
| `tools/verify_release.py` | Automated release integrity, UCI, perft and self-play checks. |

Historical releases `release/NovaZero1_GMStyle/`, `release/NovaZero2_GMStyle/` and
`release/NovaZero3_GMStyle/` are preserved unchanged.
