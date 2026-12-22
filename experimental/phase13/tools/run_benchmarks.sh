#!/usr/bin/env bash
# Phase 13 benchmark batch: nz13 (MODEL_NAME) vs Phase 12 candidate nz12, Phase 5 release and Maia.
set -u
cd "$(dirname "$0")/../../.."
MODEL_NAME="${MODEL_NAME:-exp_hyb_h128}"
CAND="./experimental/phase13/engine/nz13"
CENV="NZ13_EVALFILE=artifacts/phase13/models/${MODEL_NAME}/nnue_hkp.nz13"
OPP12="./experimental/phase12/engine/nz12"
O12ENV="NZ12_EVALFILE=artifacts/phase12/models/main/nnue768_main.nz12"
OPP5="python3 -m novazero.uci --model release/NovaZero2_GMStyle/weights/nnue_primary.npz --second-model release/NovaZero2_GMStyle/weights/nnue_secondary.npz --no-style"
B=artifacts/phase13/benchmarks
L=artifacts/phase13/logs
mkdir -p "$B" "$L"
run() {
  name="$1"; shift
  echo "=== $name start $(date -u +%H:%M:%S)"
  python3 -m experimental.phase12.tools.match --candidate-cmd "$CAND" --candidate-env "$CENV" --candidate-name "nz13_${MODEL_NAME}" "$@" \
    --out "$B/$name.json" --pgn "$B/$name.pgn" > "$L/bench_$name.log" 2>&1
  echo "=== $name exit $? $(date -u +%H:%M:%S)"
}
run "${MODEL_NAME}_vs_nz12_nodes6000" --opponent-cmd "$OPP12" --opponent-env "$O12ENV" --opponent-name nz12_main --tc nodes:6000 --games 48 --workers 10
run "${MODEL_NAME}_vs_nz12_nodes12000" --opponent-cmd "$OPP12" --opponent-env "$O12ENV" --opponent-name nz12_main --tc nodes:12000 --games 48 --workers 10
run "${MODEL_NAME}_vs_nz12_movetime100" --opponent-cmd "$OPP12" --opponent-env "$O12ENV" --opponent-name nz12_main --tc movetime:100 --games 48 --workers 10
run "${MODEL_NAME}_vs_phase5_nodes6000" --opponent-cmd "$OPP5" --opponent-name NovaZero2_GMStyle_obj --tc nodes:6000 --games 48 --workers 10
run "${MODEL_NAME}_vs_phase5_movetime100" --opponent-cmd "$OPP5" --opponent-name NovaZero2_GMStyle_obj --tc movetime:100 --games 48 --workers 10
for lvl in 1100 1300 1500; do
  run "${MODEL_NAME}_vs_maia${lvl}" --opponent-cmd "./tools/lc0/lc0 --weights=benchmarks/maia/weights/maia-${lvl}.pb.gz" --opponent-name "Maia ${lvl}" --tc movetime:100 --opponent-tc nodes:1 --games 24 --workers 6
done
echo "ALL_P13_BENCH_DONE"
