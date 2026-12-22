# Phase 10 — Performance engineering and compute accounting

Date: 2026-12-19. Evidence: `artifacts/phase10/audit.json` (hardware),
`artifacts/phase9/results_summary.json` (latency/export sizes), measured run times in
`artifacts/phase10/logs/`.

## Available hardware (measured)

- 16 CPU cores, 12,582,912 kB RAM (~12 GB), no GPU, Linux sandbox (gvisor),
  Python 3.11.2.
- Native library built locally (`make -C native`) with C++17 + AVX2; Python
  interpreter runs the UCI/benchmark harness.
- Lc0 source build attempted earlier is blocked by network: WrapDB/Meson requests
  return 403 via the workspace proxy (`tools/lc0/build_lc0.sh`); Maia models could
  not be run through Lc0 here. Stockfish source is present under
  `tools/stockfish/stockfish/` (not built/invoked in Phase 10).

## Resource costs measured this phase

| Operation | Cost |
|---|---:|
| Phase 9 training, H=64 (2.79M params), 600 steps, 407k rows, 16 threads | 42.45 s |
| Phase 10 shared_draw05 training, same config, 4 threads | 68.5 s |
| Export size (NPZ, raw floats) | ~11.15 MB per model |
| 96-game match at 6000 nodes/move, one match alone | ~4 min wall |
| Three 96-game matches in parallel (6 UCI processes, OMP=1 each) | ~4.1 min wall |
| Dataset structure audit (3 datasets, all splits, 0.9M rows) | 2.4 s |
| Calibration refit + frozen eval for 7 models | ~18 s |
| Frozen evaluation sets | v4_test 7,064 rows; gm_v3_test 7,774 rows; val 18,871 rows |

Latency microbenchmark from Phase 9 (`artifacts/phase9/results_summary.json`,
3 positions) reports 0.15-0.20 us/eval—too coarse and noisy to distinguish models;
a proper fixed-node throughput benchmark should replace it before latency is used in
promotion decisions.

## Bottlenecks and optimization options

1. **Export size and quantization.** Raw float32 NPZ exports are ~11 MB for 2.79M
   parameters. Stockfish NNUE practice (int16/int8 weights with per-layer scale)
   would cut memory and improve cache locality; must be validated for parity against
   NumPy/native before use (`nz_init_wdl_experts`/`nz_eval` parity tests exist).
2. **Inference path.** Search runs in native C++; feature extraction and UCI process
   orchestration pass through Python. A native feature extraction entry point or a
   persistent engine process per match removes Python overhead from search-time
   evaluation.
3. **Parallel search.** All benchmarks used OMP_NUM_THREADS=1 per engine so results
   are reproducible on 16 cores; a proper multi-thread search (Lazy SMP) could raise
   strength at fixed time controls if implemented without breaking determinism
   guarantees.
4. **Training throughput.** CPU training is cheap at H=64; the limitation is data
   diversity (consecutive plies) and evaluation cost of 96-game matches, not raw
   FLOPs. GPU acceleration is only justified for dissertation-scale models
   (transformer/CNN with >10M params), with the exact recipe in `TRAINING_METHODS.md`.
5. **Benchmark efficiency.** 96 games gives +/-34-42 Elo CI at 6000 nodes. Before
   running larger tournaments, archive PGNs and opening indices per match (done for
   Phase 10 runs) and consider sequential testing/SPRT with pre-registered bounds to
   avoid optional stopping bias.

## Reproducibility notes

- All Phase 10 benchmark configs fix openings, opponent command, secondary model and
  style head; hash model exports in the registry (`artifacts/phase10/experiment_registry.json`).
- Keep `OMP_NUM_THREADS=1` for all strength comparisons; record the CPU/RAM profile.
- Do not claim latency improvements from microbenchmarks with fewer than ~1,000
  eval calls; add a fixed-capacity timing config when optimizing inference.
