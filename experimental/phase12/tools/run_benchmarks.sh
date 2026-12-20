#!/usr/bin/env bash
# Phase 12 benchmark batch: experimental nz12 (model main) vs official Phase 5 release and Maia.
set -u
cd "$(dirname "$0")/../../.."
CAND="./experimental/phase12/engine/nz12"
CENV="NZ12_EVALFILE=artifacts/phase12/models/main/nnue768_main.nz12"
OPP5="python3 -m novazero.uci --model release/NovaZero2_GMStyle/weights/nnue_primary.npz --second-model release/NovaZero2_GMStyle/weights/nnue_secondary.npz --no-style"
B=artifacts/phase12/benchmarks
mkdir -p "$B"
run() {
  name="$1"; shift
  echo "=== $name start $(date -u +%H:%M:%S)"
  python3 -m experimental.phase12.tools.match --candidate-cmd "$CAND" --candidate-env "$CENV" --candidate-name nz12_main "$@" \
    --out "$B/$name.json" --pgn "$B/$name.pgn" > "artifacts/phase12/logs/bench_$name.log" 2>&1
  echo "=== $name exit $? $(date -u +%H:%M:%S)"
}
run nz12_vs_phase5_nodes6000 --opponent-cmd "$OPP5" --opponent-name NovaZero2_GMStyle_obj --tc nodes:6000 --games 48 --workers 10
run nz12_vs_phase5_nodes12000 --opponent-cmd "$OPP5" --opponent-name NovaZero2_GMStyle_obj --tc nodes:12000 --games 48 --workers 10
run nz12_vs_phase5_movetime100 --opponent-cmd "$OPP5" --opponent-name NovaZero2_GMStyle_obj --tc movetime:100 --games 48 --workers 10
run nz12_vs_maia1500 --opponent-cmd "./tools/lc0/lc0 --weights=benchmarks/maia/weights/maia-1500.pb.gz" --opponent-name "Maia 1500" --tc movetime:100 --opponent-tc nodes:1 --games 24 --workers 6
run nz12_vs_maia1100 --opponent-cmd "./tools/lc0/lc0 --weights=benchmarks/maia/weights/maia-1100.pb.gz" --opponent-name "Maia 1100" --tc movetime:100 --opponent-tc nodes:1 --games 24 --workers 6
echo "ALL_BENCH_DONE"
