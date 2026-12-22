"""NovaZero Phase 15: sequential training campaign runner (resumable at candidate granularity).

Skips a config when its out_dir already has model_card.json, otherwise trains it with
train15 in-process and logs to artifacts/phase15/logs/<name>.log.

Usage:
  python3 -m experimental.phase15.tools.run_campaign configs/phase15_e1...yaml [more...]
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
from experimental.phase15.tools import train15

LOGS = ROOT / "artifacts/phase15/logs"


class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "a")

    def write(self, s):
        sys.__stdout__.write(s)
        sys.__stdout__.flush()
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.f.flush()


def main(argv):
    LOGS.mkdir(parents=True, exist_ok=True)
    for cfg_path in argv:
        cfg = yaml.safe_load(open(ROOT / cfg_path))
        name = cfg["model"]["name"]
        out_dir = ROOT / cfg.get("out_dir", f"artifacts/phase15/models/{name}")
        if (out_dir / "model_card.json").exists():
            print(f"[campaign] skip {name}: model_card.json exists", flush=True)
            continue
        log = LOGS / f"{name}.log"
        tee = Tee(log)
        old = sys.stdout
        sys.stdout = tee
        t0 = time.time()
        try:
            print(f"[campaign] start {name} at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
            train15.main(["--config", cfg_path])
            print(f"[campaign] done {name} in {time.time() - t0:.1f}s", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"[campaign] FAILED {name}", flush=True)
        finally:
            sys.stdout = old
            tee.f.flush()
    done = []
    for cfg_path in argv:
        cfg = yaml.safe_load(open(ROOT / cfg_path))
        name = cfg["model"]["name"]
        out_dir = ROOT / cfg.get("out_dir", f"artifacts/phase15/models/{name}")
        done.append((name, (out_dir / "model_card.json").exists()))
    print("[campaign] summary:", json.dumps(done))
    return 0 if all(d for _, d in done) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
