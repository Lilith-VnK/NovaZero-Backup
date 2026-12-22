"""NovaZero Phase 15: batch evaluation of candidates (offline metrics, frozen benchmark, NPS).

Usage:
  python3 -m experimental.phase15.tools.evaluate_candidates15 \
      --candidate name=path/to/nnue.nz15 [--candidate ...] \
      [--offline] [--benchmark] [--perf] [--countermove 0|1] [--workers 2]

Each stage appends to artifacts/phase15/eval/summary.json keyed by candidate name;
finished stages are skipped unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FROZEN = "artifacts/phase14/benchmarks/tactical_endgame_v1.json"
SUMMARY = ROOT / "artifacts/phase15/eval/summary.json"


def load_summary() -> dict:
    if SUMMARY.exists():
        return json.loads(SUMMARY.read_text())
    return {}


def save_summary(s: dict) -> None:
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(s, indent=1, sort_keys=True))


def run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", action="append", required=True, help="name=path")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--countermove", default="1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    summary = load_summary()
    rc = 0
    for spec in args.candidate:
        name, _, path = spec.partition("=")
        path = str(Path(path).resolve().relative_to(ROOT)) if Path(path).is_absolute() else path
        entry = summary.setdefault(name, {"model": path})
        entry["model"] = path
        if args.offline:
            out = ROOT / "artifacts/phase15/eval" / f"{name}.json"
            if args.force or not out.exists():
                rc |= run([sys.executable, "-m", "experimental.phase15.tools.eval_model15",
                           "--model", entry["model"], "--name", name])
            if out.exists():
                d = json.loads(out.read_text())
                entry["offline"] = {k: d.get(k) for k in ("layout", "act", "params", "val", "tests", "phases", "h2_dead", "cal_slope")}
        if args.benchmark:
            bench_path = ROOT / "artifacts/phase15/benchmarks" / f"{name}_nodes6000.json"
            if args.force or not bench_path.exists():
                rc |= run([sys.executable, "-m", "experimental.phase14.tools.benchmarks14", "run",
                           "--frozen", FROZEN, "--candidate-cmd", "experimental/phase15/engine/nz15",
                           "--candidate-env", f"NZ15_EVALFILE={entry['model']};NZ14_EVALFILE={entry['model']}",
                           "--candidate-name", name, "--candidate-option", f"CounterMove={args.countermove}",
                           "--go", "nodes 6000", "--out", str(bench_path.relative_to(ROOT)),
                           "--workers", str(args.workers)])
            if bench_path.exists():
                b = json.loads(bench_path.read_text())
                s = b["summary"]
                entry["benchmark"] = {"overall": s["overall"], "tactical": s["tactical"].get("_suite_total"),
                                      "endgame": s["endgame"].get("_suite_total"),
                                      "countermove": args.countermove, "model_sha256": b.get("model_sha256"),
                                      "path": str(bench_path.relative_to(ROOT))}
        if args.perf:
            perf_path = ROOT / "artifacts/phase15/perf" / f"{name}.json"
            if args.force or not perf_path.exists():
                rc |= run([sys.executable, "-m", "experimental.phase15.tools.perf_budget15",
                           "--model", entry["model"], "--name", name])
            if perf_path.exists():
                p = json.loads(perf_path.read_text())
                entry["perf"] = {k: p[k] for k in ("nodes6000", "movetime100", "checks", "pass", "budget")}
        save_summary(summary)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
