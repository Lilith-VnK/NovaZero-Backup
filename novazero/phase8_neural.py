"""Phase 8 neural-evaluation investigation: game-phase generalization,
calibration quality, and the WDL-accuracy vs playing-strength correlation.

Reads only frozen eval sets and already-recorded benchmark results; writes
artifacts/phase8/neural_investigation.json. No training, no tuning on sealed
test sets (temperatures come from the validation split only).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .phase7_diagnose import (
    ROOT, _load_jsonl_eval, _rel, _split_arrays, _wdl_metrics,
)
from .phase5_eval import forward, load_export
from .phase6_neural_eval import fit_temperature_wide

PHASE_BUCKETS = (("opening", 0, 12), ("middlegame", 12, 36), ("endgame", 36, 10_000))


def _ply_bucket_metrics(logits: np.ndarray, target: np.ndarray, ply: np.ndarray,
                        temperature: float) -> dict:
    out = {}
    for name, lo, hi in PHASE_BUCKETS:
        mask = (ply >= lo) & (ply < hi)
        if mask.sum() == 0:
            out[name] = {"n": 0}
            continue
        m = _wdl_metrics(logits[mask], target[mask], temperature)
        out[name] = {"n": int(mask.sum()), "top1": m["top1"], "ce": m["ce"],
                     "brier": m["brier"], "ece15": m["ece15"],
                     "mean_confidence": m["mean_confidence"],
                     "pred_frac": m["pred_frac"], "true_counts": m["true_counts"]}
    return out


def _tags_bucket_metrics(logits: np.ndarray, target: np.ndarray, tags: list[list[str]],
                         temperature: float) -> dict:
    out = {}
    for name in ("opening", "middlegame", "endgame"):
        mask = np.asarray([name in t for t in tags])
        if mask.sum() == 0:
            out[name] = {"n": 0}
            continue
        m = _wdl_metrics(logits[mask], target[mask], temperature)
        out[name] = {"n": int(mask.sum()), "top1": m["top1"], "ce": m["ce"],
                     "brier": m["brier"], "ece15": m["ece15"]}
    return out


def _spearman(x: list[float], y: list[float]) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if n < 3 or rx.std() == 0 or ry.std() == 0:
        return {"n": n, "rho": None}
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return {"n": n, "rho": rho}


def evaluate_model(entry: dict, eval_sets: dict) -> dict:
    export = ROOT / entry["export"]
    if not export.exists():
        return {"export": entry["export"], "missing": True}
    model = load_export(export)
    out = {"export": entry["export"], "hidden": int(model["emb"].shape[1]), "eval_sets": {}}
    for es_name, es in eval_sets.items():
        data, calib = es["data"], es["calib"]
        logits, _ = forward(model, data["features"], data["feat_len"])
        vlogits, _ = forward(model, calib["features"], calib["feat_len"])
        temperature, val_ce_after = fit_temperature_wide(vlogits, calib["wdl"])
        if es["kind"] == "jsonl":
            overall = _wdl_metrics(logits, data["wdl"], temperature)
            out["eval_sets"][es_name] = {
                "temperature": float(temperature),
                "overall": {"n": overall["n"], "top1": overall["top1"], "ce": overall["ce"],
                            "brier": overall["brier"], "ece15": overall["ece15"],
                            "mean_confidence": overall["mean_confidence"],
                            "pred_frac": overall["pred_frac"], "true_counts": overall["true_counts"]},
                "by_phase_tags": _tags_bucket_metrics(logits, data["wdl"], data["tags"], temperature),
            }
        else:
            overall = _wdl_metrics(logits, data["wdl"], temperature)
            out["eval_sets"][es_name] = {
                "temperature": float(temperature),
                "overall": {"n": overall["n"], "top1": overall["top1"], "ce": overall["ce"],
                            "brier": overall["brier"], "ece15": overall["ece15"],
                            "mean_confidence": overall["mean_confidence"],
                            "pred_frac": overall["pred_frac"], "true_counts": overall["true_counts"]},
                "by_ply_bucket": _ply_bucket_metrics(logits, data["wdl"],
                                                     data["ply"].astype(np.float64), temperature),
            }
    return out


def strength_correlation(benchmark_files: list[dict]) -> dict:
    """Collect (candidate eval60 top-1, Elo vs Phase 5) points from recorded benchmarks."""
    points, per_model = [], {}
    for bf in benchmark_files:
        top1 = float(bf["eval60_top1"])
        path = ROOT / bf["path"]
        if not path.exists():
            continue
        rep = json.loads(path.read_text())
        for opp in rep["opponents"]:
            if opp.get("elo_estimate") is None:
                continue
            pts = points
            pts.append((top1, float(opp["elo_estimate"]), f"{bf['model']}@{opp['name']}:{bf['time_control']}"))
            per_model.setdefault(bf["model"], []).append(
                {"time_control": bf["time_control"], "elo_vs_phase5": float(opp["elo_estimate"])})
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return {
        "points": [{"model": p[2].split('@')[0], "time_control": p[2].split(':')[-1],
                    "eval60_top1": p[0], "elo_vs_phase5": p[1]} for p in points],
        "spearman_top1_vs_elo": _spearman(xs, ys),
        "per_model": per_model,
        "caveat": ("points pool two candidate models across time-control budgets; the rank "
                   "correlation is descriptive, not causal evidence (n models = 2)"),
    }


def build(config: dict) -> dict:
    t0 = time.time()
    eval_sets = {}
    for es in config["eval_sets"]:
        eval_sets[es["name"]] = {
            "kind": es["kind"],
            "data": (_load_jsonl_eval(ROOT / es["eval"]) if es["kind"] == "jsonl"
                     else _split_arrays(ROOT / es["eval"])),
            "calib": _split_arrays(ROOT / es["val"]),
        }
    models = {e["name"]: evaluate_model(e, eval_sets) for e in config["models"]}
    strength = strength_correlation(config.get("benchmark_files", []))
    return {
        "phase": 8,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.time() - t0, 2),
        "ply_bucket_definition": {name: f"{lo} <= ply < {hi}" for name, lo, hi in PHASE_BUCKETS},
        "models": models,
        "strength_correlation": strength,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = ROOT / cfg.get("out_dir", "artifacts/phase8")
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = build(cfg)
    out = out_dir / cfg.get("output_name", "neural_investigation.json")
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"wrote {_rel(out)} elapsed={rep['elapsed_sec']}s")
    for name, m in rep["models"].items():
        if m.get("missing"):
            print(f"[missing] {name}: {m['export']}")
            continue
        for es, r in m["eval_sets"].items():
            o = r["overall"]
            print(f"[{name}] {es}: top1={o['top1']:.3f} ce={o['ce']:.4f} ece15={o['ece15']:.4f} "
                  f"T={r['temperature']:.3f}")
    sc = rep["strength_correlation"]["spearman_top1_vs_elo"]
    print(f"strength correlation: rho={sc['rho']} n={sc['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
