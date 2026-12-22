"""Run a list of nz14 search-option variants against the frozen Phase 14 benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from experimental.phase14.tools import benchmarks14 as b14

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    table = []
    for v in cfg["variants"]:
        if only and v["name"] not in only:
            continue
        opts = [(k, str(val)) for k, val in (v.get("options") or {}).items()]
        res = b14.run(Path(args.frozen), "experimental/phase14/engine/nz14",
                      {"NZ14_EVALFILE": args.model}, opts, v["name"], v.get("go", "nodes 6000"),
                      out_dir / f"{v['name']}.json", args.workers,
                      int(cfg.get("child_depth", 12)),
                      cfg.get("sf_binary", "tools/stockfish/stockfish/stockfish-linux-x86-64-universal"))
        t = res["summary"]["tactical"]["_suite_total"]
        e = res["summary"]["endgame"]["_suite_total"]
        row = {"name": v["name"], "options": v.get("options") or {},
               "tactical_exact": t.get("exact_match_pct"), "tactical_loss": t.get("mean_cp_loss_cap1000"),
               "tactical_blunder": t.get("blunder_pct_300"),
               "endgame_exact": e.get("exact_match_pct"), "endgame_loss": e.get("mean_cp_loss_cap1000"),
               "endgame_blunder": e.get("blunder_pct_300")}
        table.append(row)
        print("ROW", json.dumps(row), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
