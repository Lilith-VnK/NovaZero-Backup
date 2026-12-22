"""NovaZero Phase 15: immutable baseline audit.

Verifies the Phase 13 stable release, all Phase 14 candidate checkpoints, datasets and
the frozen benchmark. Read-only with respect to historical assets; writes only under
artifacts/phase15/audit/.

Usage:
  python3 -m experimental.phase15.tools.audit_baselines
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import struct
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/phase15/audit"

STABLE_MODEL_SHA = "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4"
FROZEN_BENCH_SHA = "1a9d1fbb92f233096f2cda53f522f7414034f015eb99034ad5f99c981d2e7a0c"
CLEAN_TRAIN_SHA_PREFIX = "5e63e8e7"
CLEAN_VAL_SHA_PREFIX = "c9dae1cc"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nz14_header(path: Path) -> dict:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"NZ14NNU1":
            return {"magic": magic.decode("latin1")}
        version, in_size, hidden, hidden2 = struct.unpack("<4i", f.read(16))
        out_scale = struct.unpack("<f", f.read(4))[0]
    params = (in_size * hidden + hidden + hidden * hidden2 + hidden2 + hidden2 + hidden2 * 3 + 3)
    return {"version": version, "in_size": in_size, "hidden": hidden, "hidden2": hidden2,
            "out_scale": out_scale, "params_full": params}


def audit_models() -> list[dict]:
    rows = []
    paths = sorted(set(glob.glob(str(ROOT / "artifacts/phase14/models*/*/nnue.nz14"))))
    paths += [str(ROOT / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"),
              str(ROOT / "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13")]
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        d = {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "bytes": p.stat().st_size}
        if p.suffix == ".nz14":
            d.update(nz14_header(p))
            card = p.parent / "model_card.json"
            if card.exists():
                c = json.loads(card.read_text())
                d.update({"name": c.get("name"), "arch": c.get("arch"),
                          "best_epoch": c.get("best_epoch"), "epochs": c.get("epochs"),
                          "val_mae_cp": c.get("best_val", {}).get("mae_cp"),
                          "val_pearson": c.get("best_val", {}).get("pearson"),
                          "test_mae_cp": {k: v.get("mae_cp") for k, v in c.get("test_metrics", {}).items()}})
        rows.append(d)
    return rows


def audit_datasets() -> list[dict]:
    rows = []
    for rel in ["artifacts/phase14/datasets/sf12_wdl/train.npz",
                "artifacts/phase14/datasets/frozen_deep/val.npz",
                "artifacts/phase14/datasets/frozen_deep/test_v4.npz",
                "artifacts/phase14/datasets/frozen_deep/test_b3.npz",
                "artifacts/phase14/datasets/frozen_deep/test_b4_clean.npz",
                "artifacts/phase13/datasets/expanded_sf10/train.npz",
                "artifacts/phase13/datasets/test_b4_clean.npz"]:
        p = ROOT / rel
        if p.exists():
            rows.append({"path": rel, "sha256": sha256_file(p), "bytes": p.stat().st_size})
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    stable = ROOT / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"
    stable_sha = sha256_file(stable)
    registry = json.loads((ROOT / "release/stable_release.json").read_text())
    bench = ROOT / "artifacts/phase14/benchmarks/tactical_endgame_v1.json"
    bench_sha = sha256_file(bench)
    models = audit_models()
    datasets = audit_datasets()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
    except Exception:
        head, dirty = None, None
    engine = ROOT / "experimental/phase14/engine/nz14"
    train = next((d for d in datasets if d["path"] == "artifacts/phase14/datasets/sf12_wdl/train.npz"), None)
    val = next((d for d in datasets if d["path"] == "artifacts/phase14/datasets/frozen_deep/val.npz"), None)
    checks = {
        "stable_model_sha_match": stable_sha == STABLE_MODEL_SHA,
        "frozen_bench_sha_match": bench_sha == FROZEN_BENCH_SHA,
        "stable_registry_names_phase13": "NovaZero3" in json.dumps(registry),
        "clean_train_sha_prefix_match": bool(train and train["sha256"].startswith(CLEAN_TRAIN_SHA_PREFIX)),
        "clean_val_sha_prefix_match": bool(val and val["sha256"].startswith(CLEAN_VAL_SHA_PREFIX)),
    }
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": head, "git_dirty_at_audit": bool(dirty),
        "stable_release_registry": registry,
        "stable_model": {"path": str(stable.relative_to(ROOT)), "sha256": stable_sha},
        "frozen_benchmark": {"path": str(bench.relative_to(ROOT)), "sha256": bench_sha},
        "engine_binary": {"path": str(engine.relative_to(ROOT)),
                          "sha256": sha256_file(engine) if engine.exists() else None},
        "models": models,
        "datasets": datasets,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    (OUT / "baseline_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"checks": checks, "all_checks_pass": out["all_checks_pass"],
                      "n_models": len(models), "n_datasets": len(datasets),
                      "stable_sha": stable_sha[:16], "bench_sha": bench_sha[:16],
                      "engine_sha": (out["engine_binary"]["sha256"] or "")[:16]}, indent=1))
    return 0 if out["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
