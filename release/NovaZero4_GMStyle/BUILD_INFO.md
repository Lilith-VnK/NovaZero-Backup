# Build information — NovaZero4_GMStyle

## Engine binary

| Field | Value |
|---|---|
| File | `engine/nz15` |
| Source | `experimental/phase15/engine/uci.cpp` (with `board.hpp`, `nnue.hpp`, `search.hpp`) |
| Compiler | g++ (Debian 12.2.0-14+deb12u1) 12.2.0 |
| Command | `g++ -O3 -std=c++17 -march=x86-64-v3 -fno-math-errno -Wall -Wextra -pthread -o release/NovaZero4_GMStyle/engine/nz15 experimental/phase15/engine/uci.cpp` |
| Size | 154,896 bytes |
| SHA-256 | `1b8a5594ccbd582c1ab7942474b6d1962e36837fb5600159a614416686b08623` |
| UCI protocol | UCI (`uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `setoption`, `eval`, `perft`, `quit`) |
| Underlying UCI id | `id name NovaZero15-Experimental`, `id author NovaZero Phase 15` (the release launcher reports `NovaZero4_GMStyle`) |

### SIMD and runtime

- Built for `x86-64-v3` (AVX2, FMA, BMI1/BMI2, SSE4.2, POPCNT).
- `objdump -d release/NovaZero4_GMStyle/engine/nz15` reports 0 `zmm` (AVX-512) instructions and
  AVX2/FMA (`ymm`, `vfmadd`) instructions, so the binary does not require AVX-512.
- Dynamic dependencies: `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` (glibc).
- Tested on this repository's Linux x86-64 workspace (glibc 2.36, 2 CPUs, 12 GB RAM).
- Inference budget check (`experimental/phase15/tools/perf_budget15.py` against this binary):
  1,200,000 NPS at 6,000 nodes (budget ≥ 866,309), mean depth 5.83 (budget ≥ 5.6),
  mean `movetime 100` wall time 94.9 ms (budget ≤ 110 ms) — PASS.
  Report: `reports/phase15_stable_promotion/production_perf_v3.json`.

### Relationship to the experimental binary

The Phase 15 match results were produced with `experimental/phase15/engine/nz15` (SHA-256
`7a657515116e5f3efe91ded12e79bc6caa084b9fdbfdacc6d376fcc431cbcd8f`, built with
`-march=native`). The production binary is compiled from the same source with the same flags
except `-march=x86-64-v3`. On 150 frozen benchmark positions both binaries returned identical
NNUE evaluations (0 differences) and the same `go depth 8` best move (`e2e4`).

## Model

| Field | Value |
|---|---|
| File | `weights/nnue_phase15_e3_shared_mirror_h128.nz15` |
| Format | `NZ15NNU1` |
| Layout / activation | `shared_mirror` / ReLU |
| Parameters | 114,881 |
| SHA-256 | `95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3` |
| Provenance | Byte-identical copy of `artifacts/phase15/models/phase15_e3_h128_shared_mirror_relu_e40/nnue.nz15` |
