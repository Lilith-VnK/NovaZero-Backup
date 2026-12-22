# NovaZero2_GMStyle — NovaZero Phase 5 UCI engine

NovaZero2_GMStyle is the Phase 5 release candidate of the NovaZero hybrid chess engine: a C++17
NNUE search (HalfKP + shared piece-square features, WDL + policy heads) with a Python
UCI layer that blends objective play with a human-GM style head.

## Requirements

- Linux x86-64 with AVX2 and OpenMP
- Python 3.11+ with numpy only (no PyTorch, no python-chess needed at runtime)

## Run

```bash
./NovaZero2_GMStyle
```

UCI options include UseStyle, StyleWeight, ObjectiveMarginCp, PolicyOrdering, Depth,
Move Overhead, Hash and Threads. Without a GUI:

```bash
printf 'uci\nisready\nposition startpos\ngo movetime 200\nquit\n' | ./NovaZero2_GMStyle
```

## Contents

- `NovaZero2_GMStyle` — UCI launcher
- `weights/nnue_primary.npz`, `weights/nnue_secondary.npz`, `weights/style_head.npz`
- `novazero/` — runtime package; `native/` — C++ sources and prebuilt `libnovazero.so`
- `MODEL_CARD.md`, `LICENSE_AUDIT.md`, `manifest.json`
