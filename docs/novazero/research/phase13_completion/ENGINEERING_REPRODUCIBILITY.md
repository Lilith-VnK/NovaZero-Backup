# Phase 13 Completion: Engineering, Build and Reproducibility

## Engine build

- Source: `experimental/phase13/engine/` (C++17, HalfKP hybrid king-relative NNUE + alpha-beta).
- Default build: `make -C experimental/phase13/engine` (`-O3 -std=c++17 -march=native`,
  `PORTABLE=0`). Current binary SHA-256:
  `81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962`.
- Reproducibility: building `uci.cpp` with the same flags into a separate path produced
  the identical SHA-256 (`81bd03d6...`), verified by byte comparison.
- Portable option: `PORTABLE=1 make -C experimental/phase13/engine` uses
  `-mtune=generic` without `-march=native` for deployment on CPUs without the build
  host's ISA. Default benchmark numbers use the native build on the recorded hardware
  (16 vCPU gVisor x86-64, 12 GB RAM).
- Engine identity: UCI `id name NovaZero13-Experimental`.
- UCI additions: `searchmoves` root filtering (used by the policy wrapper and covered
  by `test_engine_honors_searchmoves_restriction`).
- Binary rebuild history: dense matches and Stockfish anchors used pre-change binary
  `b192fede...`; policy matches and the endgame-weighted match used current
  `81bd03d6...`. The old artifact `nz13_ce755171_..._pre_phase13_identity` is kept in
  `artifacts/phase13/completion/engine/`. Historical manifest differences on 5 engine
  files (Makefile, board.hpp, search.hpp, train_hkp.py, nz13) are intentional and
  documented in `verification.json`; the official release was not touched.

## Verification commands run (final code)

- `python3 -m pytest -q` -> 161 passed in 53.54s (log:
  `artifacts/phase13/completion/transcripts/pytest_full.log`).
- `python3 -m pytest -q tests/test_phase13.py tests/test_phase13_completion.py` ->
  22 passed in 17.66s (log `transcripts/pytest_phase13.log`).
- `python3 -m compileall -q novazero experimental benchmarks tests` -> exit 0,
  0.16s (log `transcripts/compileall.log`), run after the final source edit.
- `python3 experimental/phase13/tools/verify_completion.py` -> all checks OK
  (`artifacts/phase13/completion/verification.json`).
- Weight hashes: `sha256sum -c benchmarks/maia/weights/SHA256SUMS` -> all 5 OK.

## Covered behaviours in tests

- Perft on standard positions and correctness of engine move generation.
- Python-native eval parity and incremental accumulator equals fresh evaluation.
- Fixed-node search determinism (20/20 identical moves in search quality analysis).
- Invalid-FEN handling, UCI handshake, option handling, full move history.
- Repetition handling regression and legal PV/PGN replay.
- Leakage audit for evaluation sets and expanded dataset.
- Corrected match runner: Elo CI boundaries, opening bank legality, config hashing.

## Artifact verification (`verification.json`)

- 867 Phase 5-12 baseline files hash-match the preservation manifest (0 mismatches/missing).
- Model exports and checkpoints: exp_hyb_h128 export
  `bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4`, matched model
  card; exp_kb1_h256_e12 and exp_hyb_h128_ew3 card hashes match; policy net hashed.
- Datasets: expanded_sf10 train.npz (734,709 rows) matches its manifest SHA-256 and
  zero leakage vs eval sets; test_b4_clean.npz (8,510 rows) matches audit SHA-256
  `86c67550...`, removed 517 train-overlap rows, 0 FEN overlap with expanded train.
- All 12 completion JSON/PGN matches (9 benchmarks + 3 Stockfish anchors) replay
  legally, game counts and W/D/L/score recompute exactly, 0 forfeits, 0 illegal moves,
  0 overruns.
- Maia series: 300 PGN games replay legally, 100 per level, 0 forfeits/illegal moves,
  summary JSONs match CSV, metadata checkpoint/binary/weights hashes match current files.
- Reported Maia percentage defect fixed: `maia_bench.py` and `maia_report.py` used
  200 instead of 100 in per-color score percentage; corrected and summaries
  regenerated from the CSV.

## Performance / resource measurements

`analysis/model_comparison.json` and `analysis/search_quality.json`:
- exp_hyb_h128: eval latency mean 0.0934 ms/position; at 6000 nodes mean depth 5.133,
  1.152M NPS (3.23 ms); at movetime 100 ms observed depth 9.033, 1.139M NPS.
  search_quality (40 positions): 6000 nodes mean depth 5.025, 1.787M NPS;
  100 ms wall mean 94.58 ms, p95 97.19 ms, 0/40 over 150 ms.
- exp_kb1_h256_e12: eval latency mean 0.0887 ms/position; at 6000 nodes mean depth
  5.000, 0.884M NPS (4.77 ms); at movetime depth 8.400, 0.870M NPS. Hybrid is ~30%
  faster in search NPS and reaches slightly higher depth at equal nodes/time.
- Fixed-node determinism: 20/20 identical move, depth and score; tactical stability
  4000 vs 6000 nodes same move 80%, 6000 vs 12000 same move 60%,
  mean |score change| 19.53 cp, 0% changes > 100 cp.
- compileall timing recorded in `transcripts/compileall.log` (measured after the final
  source edit; earlier reported timing was from a pre-edit run and is superseded).
