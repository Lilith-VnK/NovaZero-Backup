# NovaZero1_GMStyle — UCI chess engine release

NovaZero1_GMStyle is the Phase 4 release of the NovaZero hybrid chess engine: a C++17 NNUE
search with a Python UCI layer that blends objective play (verified margin of 40 cp)
with a human-GM style head trained on CC0 Lichess 2400+ titled games.

## Requirements

- Linux x86-64 with AVX2 (the bundled native library was compiled with `-mavx2 -mfma`).
- Python 3.11+ with `numpy` (runtime). No PyTorch, no python-chess needed.

## Run

```bash
./NovaZero1_GMStyle
```

or drive it from any UCI GUI / `cutechess-cli` / `python-chess`:

```bash
python3 - <<'PY'
import subprocess
p = subprocess.Popen(["./NovaZero1_GMStyle"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
for cmd in ["uci", "isready", "position startpos moves e2e4 e7e5", "go movetime 100", "quit"]:
    p.stdin.write(cmd + "\n"); p.stdin.flush()
print(p.communicate()[0])
PY
```

## UCI identity and options

- `id name NovaZero1_GMStyle` · `id author NovaZero1`
- `UseStyle` (check, default true): enable the style decision layer. Set false for
  objective-only play.
- `StyleWeight` (spin 0..300, default 100 = 1.0): weight of the human-GM move prior
  among moves inside the objective margin.
- `ObjectiveMarginCp` (spin 0..500, default 40): maximum objective score loss (centipawns)
  allowed for a style choice. Every style move is re-verified; if verification fails,
  the objective best move is played.
- `RiskAversion` (spin 0..200, default 50 = 0.5): risk penalty for uncertain lines.
- `RefineRootMoves` (spin 0..64, default 16): root moves refined for candidate selection.
- `PolicyOrdering` (check, default false): use the policy head to order moves in search.
- `Depth` (spin 1..64, default 64): depth cap for time-limited searches.
- `Move Overhead` (spin ms, default 15): extra safety margin subtracted from the clock.
- `Hash` (spin MB, default 16): transposition table size (mapped to persistent TT bits).
- `Threads` (spin, default 1): accepted for compatibility; search is single-threaded.

## Time management

For `go movetime M` (or clocks `wtime/btime/winc/binc`), the engine reserves the
`Move Overhead` and splits the remaining budget: 45% main iterative-deepening search,
up to 20% for the first move verification, up to 20% for a fallback verification.
In the Phase 4 gauntlet at 50 ms/move, all moves stayed within 1.5x budget + 20 ms.

## Files

- `NovaZero1_GMStyle` — launcher script.
- `novazero/` — UCI runtime package (`uci.py`, `hybrid.py`, `style.py`, `native.py`,
  `board.py`, `encoding.py`, `features.py`).
- `native/` — C++17 source, Makefile and prebuilt `libnovazero.so`.
- `weights/` — NNUE primary/secondary and style-head weights.
- `MODEL_CARD.md` / `MODEL_CARD.json` — model card and measured metrics.
- `LICENSES.md` / `license_audit.json` — license audit (read the flagged risk).
- `manifest.json` — file hashes, source checkpoint hashes, environment and repro commands.
- `reproduce/` — frozen configs from Phases 1-4.

## Known limitations and license warning

- Smoke-scale NNUE weights (20k training rows on CPU) give modest strength. See
  `MODEL_CARD.md` for the external Stockfish gauntlet numbers; they are reported as
  measured, including losses.
- The NNUE weights derive from Maxlegrec/ChessFENS, whose Hugging Face card declares no
  license. Do not redistribute publicly until that data provenance is replaced with a
  CC0 source and retrained (see `LICENSES.md`).
- Do not use this engine to cheat in online games.
