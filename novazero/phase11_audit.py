"""Phase 11 start-of-phase audit and baseline integrity report.

Reads Phase 5-10 artifacts without modifying them and writes
artifacts/phase11/audit.json plus artifacts/phase11/preservation/baseline_hashes.json.
Run: python -m novazero.phase11_audit
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

PHASE = 11
OFFICIAL_RELEASE = "release/NovaZero2_GMStyle"
OUT_DIR = "artifacts/phase11"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: str):
    with open(path) as fh:
        return json.load(fh)


def _baseline_paths() -> list[str]:
    paths = sorted(glob.glob(f"{OFFICIAL_RELEASE}/**/*", recursive=True))
    paths = [p for p in paths if os.path.isfile(p)]
    for phase in range(5, 11):
        for name in ("results_summary.json", "promotion_decision.json"):
            p = f"artifacts/phase{phase}/{name}"
            if os.path.isfile(p):
                paths.append(p)
    for p in [
        "artifacts/phase10/audit.json",
        "artifacts/phase10/calibration.json",
        "artifacts/phase10/dataset_structure.json",
        "artifacts/phase10/experiment_registry.json",
        "artifacts/phase10/preregistration.json",
        "artifacts/phase10/preregistration_e10_3.json",
        "artifacts/phase10/preregistration_e10_4.json",
        "artifacts/phase9/neural_investigation_draw05.json",
        "artifacts/phase9/evaluator_comparison_draw05.json",
    ]:
        if os.path.isfile(p):
            paths.append(p)
    paths.extend(sorted(glob.glob("artifacts/phase10/benchmarks/*.json")))
    return sorted(set(paths))


def _verify_saved_baseline(path: str) -> dict:
    if not os.path.isfile(path):
        return {"path": path, "present": False, "checked": 0, "ok": False, "mismatches": []}
    saved = _read_json(path)
    mismatches = []
    for rel, item in saved.items():
        expected = item.get("sha256") if isinstance(item, dict) else None
        if not os.path.isfile(rel):
            mismatches.append({"path": rel, "reason": "missing"})
        elif expected is None or sha256_file(rel) != expected:
            mismatches.append({"path": rel, "reason": "hash_mismatch"})
    return {
        "path": path,
        "present": True,
        "checked": len(saved),
        "ok": not mismatches,
        "mismatches": mismatches,
    }


def _verify_release_manifest() -> dict:
    manifest_path = f"{OFFICIAL_RELEASE}/manifest.json"
    manifest = _read_json(manifest_path)
    results = []
    for role, entry in manifest.get("weights", {}).items():
        rel = os.path.join(OFFICIAL_RELEASE, entry.get("path", ""))
        expected = entry.get("sha256")
        actual = sha256_file(rel) if os.path.isfile(rel) else None
        results.append({"role": role, "path": rel, "ok": actual is not None and actual == expected})
    return {"manifest": manifest_path, "weights_ok": all(r["ok"] for r in results),
            "weights": results}


def _dataset_audit() -> dict:
    out = {}
    for split in ("train", "val"):
        path = f"artifacts/phase6/union_v3/{split}.npz"
        z = np.load(path)
        gh = z["game_hash"]
        _, counts = np.unique(gh, return_counts=True)
        fens = z["fens"]
        out[split] = {
            "path": path,
            "rows": int(len(gh)),
            "games": int(len(counts)),
            "unique_fens": int(len(np.unique(fens))),
            "duplicate_fen_rows": int(len(fens) - len(np.unique(fens))),
            "rows_per_game": {
                "min": int(counts.min()),
                "median": float(np.median(counts)),
                "p90": float(np.percentile(counts, 90)),
                "max": int(counts.max()),
            },
            "domain_id_counts": {str(i): int((z["domain_id"] == i).sum())
                                 for i in range(int(z["domain_id"].max()) + 1)},
            "side_counts": {str(i): int((z["side"] == i).sum())
                            for i in range(int(z["side"].max()) + 1)},
        }
    return out


def _phase10_style_check() -> dict:
    configs = sorted(glob.glob("configs/phase10_*.yaml"))
    bench = [c for c in configs if "bench" in c or "confirm" in c or "sweep" in c]
    uses_style = {}
    for path in bench:
        text = Path(path).read_text()
        uses_style[Path(path).name] = "--style" in text
    uci = Path("novazero/uci.py").read_text()
    margin = None
    import re
    m = re.search(r"objective_margin_cp\s*=\s*(\d+)", uci)
    if m:
        margin = int(m.group(1))
    return {
        "benchmark_configs": len(bench),
        "all_use_style_head": bool(bench) and all(uses_style.values()),
        "style_flags": uses_style,
        "default_objective_margin_cp_in_uci": margin,
    }


def _phase10_key_findings() -> dict:
    summary = _read_json("artifacts/phase10/results_summary.json")
    decision = _read_json("artifacts/phase10/promotion_decision.json")
    return {
        "decision": decision.get("decision"),
        "official_release": decision.get("official_release"),
        "failing_checks": decision.get("failing_checks"),
        "preservation_ok": decision.get("preservation_ok"),
        "summary_preservation": {k: v for k, v in summary.get("preservation", {}).items()
                                 if k != "files"},
        "factorial_e10_3": summary.get("factorial_e10_3"),
        "confirmation_e10_4": summary.get("confirmation_e10_4"),
    }


def run(out_dir: str = OUT_DIR) -> dict:
    os.makedirs(os.path.join(out_dir, "preservation"), exist_ok=True)
    baseline_path = os.path.join(out_dir, "preservation", "baseline_hashes.json")
    phase10_baseline_path = "artifacts/phase10/preservation/baseline_hashes.json"
    prior_check = _verify_saved_baseline(phase10_baseline_path)
    release_check = _verify_release_manifest()
    dataset = _dataset_audit()
    style = _phase10_style_check()
    findings = _phase10_key_findings()

    baseline = {}
    if os.path.isfile(phase10_baseline_path):
        for rel, item in _read_json(phase10_baseline_path).items():
            if os.path.isfile(rel):
                baseline[rel] = {"sha256": sha256_file(rel)}
    for rel in _baseline_paths():
        baseline[rel] = {"sha256": sha256_file(rel)}
    with open(baseline_path, "w") as fh:
        json.dump(baseline, fh, indent=1, sort_keys=True)

    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        torch_version = torch.__version__
    except Exception:
        cuda = False
        torch_version = None
    hardware = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cuda_available": cuda,
        "torch_version": torch_version,
    }
    bottlenecks = [
        "Phase 10 style-margin confound: every benchmark used the style head, whose fixed "
        "40 cp objective margin is evaluated on WDL-derived centipawns that rescale with "
        "temperature and draw weighting.",
        "Evaluation calibration and practical playing strength are separate objectives; "
        "validation CE/ECE improvements did not imply match gains at 12000 nodes or 100 ms.",
        "Training data is position-dense (median 51 rows/game in union_v3 train) and "
        "contains repeated positions; game-level cap/stratification has not been tested.",
        "Fixed-time behavior differs from fixed-node behavior; refinement time, depth, and "
        "candidate-set width must be measured separately from objective-only search.",
        "GM-identity metrics need to be measured separately from objective Elo, with frozen "
        "splits and a fixed external verifier.",
    ]
    audit = {
        "phase": PHASE,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hardware,
        "preservation": {
            "phase10_baseline_check": prior_check,
            "release_manifest_check": release_check,
            "phase11_baseline_path": baseline_path,
            "phase11_baseline_files": len(baseline),
            "phase11_baseline_sha256": sha256_file(baseline_path),
        },
        "phase10_style_confound": style,
        "phase10_findings": findings,
        "dataset_structure": dataset,
        "bottlenecks": bottlenecks,
    }
    with open(os.path.join(out_dir, "audit.json"), "w") as fh:
        json.dump(audit, fh, indent=1)
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    result = run(args.out_dir)
    print(json.dumps({
        "out_dir": args.out_dir,
        "phase10_baseline_ok": result["preservation"]["phase10_baseline_check"]["ok"],
        "release_weights_ok": result["preservation"]["release_manifest_check"]["weights_ok"],
        "phase11_baseline_files": result["preservation"]["phase11_baseline_files"],
        "phase10_benchmark_configs": result["phase10_style_confound"]["benchmark_configs"],
        "all_style_head": result["phase10_style_confound"]["all_use_style_head"],
        "default_margin_cp": result["phase10_style_confound"]["default_objective_margin_cp_in_uci"],
    }, indent=1))


if __name__ == "__main__":
    main()
