"""NovaZero Phase 15: inference performance budget for nz15 candidates.

Measures nz15 on the same 30 frozen benchmark positions used in the diagnosis
(artifacts/phase15/diagnosis/engine_stats.json) at `go nodes 6000` and
`go movetime 100`, then checks the Phase 15 budget:

  * NPS at nodes 6000 >= 90% of the Phase 13 stable baseline (962,566 NPS)
  * mean wall time at `go movetime 100` <= 110 ms (baseline 94.8 ms + ~15%)
  * mean nominal depth at nodes 6000 >= 5.6 (Phase 13 baseline)

Writes artifacts/phase15/perf/<name>.json and exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "artifacts/phase14/benchmarks/tactical_endgame_v1.json"

BUDGET = {
    "nps_min": int(0.90 * 962566),
    "movetime100_wall_max_ms": 110.0,
    "nodes6000_mean_depth_min": 5.6,
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--engine", default="experimental/phase15/engine/nz15")
    ap.add_argument("--out", default="artifacts/phase15/perf")
    args = ap.parse_args(argv)

    from experimental.phase15.tools.diagnose_phase14 import PersistentUci

    model = Path(args.model).resolve()
    engine = (ROOT / args.engine).resolve()
    rows = json.loads(BENCH.read_text())["rows"]
    step = max(1, len(rows) // 30)
    sample = rows[::step][:30]
    env = dict(os.environ)
    env["NZ15_EVALFILE"] = str(model)
    proc = PersistentUci(engine, env)
    depths, walls, times, scores = [], [], [], []
    for r in sample:
        info = proc.go(r["fen"], "go nodes 6000")
        depths.append(info["depth"])
        walls.append(info["wall_s"])
        times.append(info["time"] or 0)
        scores.append(info["score"])
    tm_wall, tm_depth, tm_nodes = [], [], []
    for r in sample[:10]:
        info = proc.go(r["fen"], "go movetime 100")
        tm_wall.append(info["wall_s"])
        tm_depth.append(info["depth"])
        tm_nodes.append(info["nodes"] or 0)
    proc.close()
    mean_go_ms = float(np.mean(times))
    nps = int(6000 / max(mean_go_ms / 1000.0, 1e-6))
    mt_wall_ms = round(1000 * float(np.mean(tm_wall)), 1)
    mean_depth = round(float(np.mean(depths)), 2)
    rep = {
        "name": args.name,
        "engine": str(engine.relative_to(ROOT)),
        "engine_sha256": sha256(engine),
        "model": str(model.relative_to(ROOT)),
        "model_sha256": sha256(model),
        "nodes6000": {
            "n": len(sample), "mean_depth": mean_depth,
            "median_depth": float(np.median(depths)), "min_depth": int(min(depths)),
            "mean_go_ms": round(mean_go_ms, 2), "mean_wall_ms": round(1000 * float(np.mean(walls)), 1),
            "nps_from_go_ms": nps, "mate_scores": sum(1 for s in scores if s and "mate" in s),
        },
        "movetime100": {
            "n": 10, "mean_wall_ms": mt_wall_ms, "max_wall_ms": round(1000 * float(np.max(tm_wall)), 1),
            "mean_depth": round(float(np.mean(tm_depth)), 2), "mean_nodes": int(np.mean(tm_nodes)),
        },
        "budget": BUDGET,
    }
    checks = {
        "nps": nps >= BUDGET["nps_min"],
        "movetime100_wall": mt_wall_ms <= BUDGET["movetime100_wall_max_ms"],
        "nodes6000_depth": mean_depth >= BUDGET["nodes6000_mean_depth_min"],
    }
    rep["checks"] = checks
    rep["pass"] = all(checks.values())
    out = ROOT / args.out / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("name", "nodes6000", "movetime100", "checks", "pass")}, indent=1))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
