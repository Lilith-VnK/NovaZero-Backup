"""Assemble the Phase 7 experiment registry and results summary from real artifacts.

Reads only files produced by Phase 7/Phase 5/Phase 6 runs on disk and writes
artifacts/phase7/experiment_registry.json and artifacts/phase7/results_summary.json.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: str):
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def build() -> dict:
    curves = {}
    for p in ["artifacts/phase7/experiment_eval.json", "artifacts/phase7/wdl_diagnosis.json"]:
        d = _load(p)
        if d:
            for k, v in d.get("training_curves", {}).items():
                curves[k] = v
    # experiment eval metrics are keyed by model name equal to the training out_dir name.
    exp_eval = _load("artifacts/phase7/experiment_eval.json") or {}
    exps = []
    for name, c in sorted(curves.items()):
        if not str(c.get("metrics_path", "")).startswith("artifacts/phase7/"):
            continue
        cfg_path = c.get("config_path")
        run_dir = (ROOT / c["metrics_path"]).parent
        ev = exp_eval.get("models", {}).get(name, {})
        sets = ev.get("eval_sets", {})
        exps.append({
            "name": name,
            "config": cfg_path,
            "config_sha256": _sha(ROOT / cfg_path) if cfg_path else None,
            "seed": c.get("seed"), "H": c.get("H"), "H2": c.get("H2"),
            "batch_size": c.get("batch_size"), "epochs": c.get("epochs"), "lr": c.get("lr"),
            "train_policy": c.get("train_policy"), "policy_weight": c.get("policy_weight"),
            "steps": c.get("steps"), "train_rows": c.get("train_rows"), "params": c.get("params"),
            "elapsed_sec": c.get("elapsed_sec"),
            "best_step": (c.get("best_val") or {}).get("step"),
            "best_val": (c.get("best_val") or {}).get("metrics"),
            "model_export": str((run_dir / "model_export.npz").relative_to(ROOT)),
            "model_export_sha256": _sha(run_dir / "model_export.npz"),
            "model_pt_sha256": _sha(run_dir / "model.pt"),
            "eval60_wdl_top1": (sets.get("eval60", {}).get("wdl_calibrated") or {}).get("top1"),
            "v4_test": {k: (sets.get("v4_test", {}).get("wdl_calibrated") or {}).get(k) for k in ("top1", "ce", "brier", "ece15")},
            "gm_v3_test": {k: (sets.get("gm_v3_test", {}).get("wdl_calibrated") or {}).get(k) for k in ("top1", "ce", "brier", "ece15")},
            "v4_test_policy": sets.get("v4_test", {}).get("policy"),
            "gm_v3_test_policy": sets.get("gm_v3_test", {}).get("policy"),
        })
    registry = {
        "phase": 7,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "official_baseline": "release/NovaZero2_GMStyle (Phase 5)",
        "training_experiments": exps,
        "artifacts": {
            name: {"path": p, "sha256": _sha(ROOT / p)}
            for name, p in {
                "registry": "artifacts/phase7/registry.json",
                "wdl_diagnosis": "artifacts/phase7/wdl_diagnosis.json",
                "experiment_eval": "artifacts/phase7/experiment_eval.json",
                "paired_eval": "artifacts/phase7/paired_eval.json",
                "search_neural": "artifacts/phase7/search_neural.json",
                "style_report": "artifacts/phase7/style_report.json",
                "gm_audit_v3": "artifacts/phase7/gm_dataset_audit_v3.json",
                "gm_audit_v4": "artifacts/phase7/gm_dataset_audit_v4.json",
                "gm_v4_manifest": "artifacts/phase7/gm_broadcast_v4/manifest.json",
            }.items()
        },
    }
    summary = {
        "phase": 7,
        "created_utc": registry["created_utc"],
        "official_release": "release/NovaZero2_GMStyle (Phase 5); unchanged",
        "experimental_candidates": ["artifacts/phase7/models/union_h64_selwdl_draw05", "artifacts/phase7/models/union_h64_selwdl_domain", "artifacts/phase7/models/union_h64_selwdl", "artifacts/phase7/models/v4_h64_p6recipe", "artifacts/phase7/models/union_h32_p5recipe"],
        "promotion": "none; Phase 5 remains the official baseline, Phase 7 candidate stays experimental",
        "baseline_metrics": {
            "phase5_release": (exp_eval.get("models", {}).get("p5_h32_release", {}).get("eval_sets")),
            "phase6_union_h64": (exp_eval.get("models", {}).get("union_h64_cal_p6", {}).get("eval_sets")),
        },
        "experiment_eval": {k: {s: {kk: vv for kk, vv in sv.items() if kk in ("wdl_calibrated", "policy", "temperature_from_v4_val")}
                                 for s, sv in (v.get("eval_sets") or {}).items()} for k, v in exp_eval.get("models", {}).items()},
        "paired_eval": _load("artifacts/phase7/paired_eval.json"),
        "search_neural": _load("artifacts/phase7/search_neural.json"),
        "style_report": _load("artifacts/phase7/style_report.json"),
        "gm_audit_v3": _load("artifacts/phase7/gm_dataset_audit_v3.json"),
        "gm_audit_v4": _load("artifacts/phase7/gm_dataset_audit_v4.json"),
        "benchmarks": {},
    }
    for p in sorted((ROOT / "artifacts/phase7/benchmark_analysis").glob("*.json")) if (ROOT / "artifacts/phase7/benchmark_analysis").exists() else []:
        summary["benchmarks"][p.stem] = json.loads(p.read_text())
    (ROOT / "artifacts/phase7/experiment_registry.json").write_text(json.dumps(registry, indent=1) + "\n")
    (ROOT / "artifacts/phase7/results_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return {"experiments": len(exps), "benchmarks": len(summary["benchmarks"])}


def main() -> int:
    print(json.dumps(build(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
