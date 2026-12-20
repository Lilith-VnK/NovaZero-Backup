"""Phase 10: post-hoc WDL temperature calibration for single-head and expert models.

Fits 1/T on a validation split (union_v3 val by default) through the deployment
ModelEvaluator path, reports frozen evaluation before and after scaling, and writes
calibrated copies without overwriting source exports. Scaling every WDL head by the same
1/T divides the final logits by T for hard-expert and soft-gated mixtures alike.

Usage: python -m novazero.phase10_calibration --config configs/phase10_calibrate.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .model_eval import ModelEvaluator
from .phase5_calibrate import fit_temperature
from .phase_signal import material_array

REPO = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def ece15(probs: np.ndarray, labels: np.ndarray) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            e += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return e


def metrics(logits: np.ndarray, wdl: np.ndarray, temperature: float = 1.0) -> dict:
    probs = _softmax(logits / float(temperature))
    labels = wdl.argmax(axis=1)
    return {
        "n": int(len(labels)),
        "top1": float((probs.argmax(axis=1) == labels).mean()),
        "ce": float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-9, 1.0)).mean()),
        "brier": float(((probs - wdl) ** 2).sum(axis=1).mean()),
        "ece15": float(ece15(probs, labels)),
        "draw_pred_rate": float(probs[:, 1].mean()),
    }


def raw_logits_for_split(ev: ModelEvaluator, split_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(split_path)
    features = z["features"]
    feat_len = z["feat_len"].astype(np.int64)
    mats = material_array(z["fens"])
    n = features.shape[0]
    logits = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        k = int(feat_len[i])
        feats = [int(v) for v in features[i, :k]]
        raw, _ = ev.forward_features_raw(feats, material=int(mats[i]))
        logits[i] = raw
    return logits, z["wdl"].astype(np.float64), mats


def scale_export(data: dict, temperature: float) -> dict:
    out = {k: data[k] for k in data.files}
    scaled = 0
    for key in list(out):
        if key == "w_wdl" or (key.startswith("w_wdl_") and key[6:].isdigit()):
            out[key] = out[key] / np.float32(temperature)
            scaled += 1
        elif key == "b_wdl" or (key.startswith("b_wdl_") and key[6:].isdigit()):
            out[key] = out[key] / np.float32(temperature)
    if scaled == 0:
        raise ValueError("no WDL head keys found in export")
    return out


def _bucket_metrics(logits, wdl, mats, temperature, mask):
    if mask.sum() == 0:
        return {"n": 0}
    return metrics(logits[mask], wdl[mask], temperature)


def run(config: dict) -> dict:
    val_path = str(REPO / config["val_npz"]) if not Path(config["val_npz"]).is_absolute() else config["val_npz"]
    test_paths = config["test_npz"]
    report = {
        "phase": 10,
        "val_npz": config["val_npz"],
        "test_npz": test_paths,
        "models": {},
    }
    for entry in config["models"]:
        name = entry["name"]
        src = REPO / entry["src"]
        ev = ModelEvaluator(str(src))
        val_logits, val_wdl, val_mats = raw_logits_for_split(ev, val_path)
        model_tests = {}
        for set_name, set_path in test_paths.items():
            p = REPO / set_path if not Path(set_path).is_absolute() else Path(set_path)
            model_tests[set_name] = raw_logits_for_split(ev, str(p))
        temperature, val_ce_after = fit_temperature(val_logits, val_wdl)
        result = {
            "src": entry["src"],
            "src_sha256": _sha(src),
            "temperature": float(temperature),
            "val": {
                "before": metrics(val_logits, val_wdl, 1.0),
                "after": metrics(val_logits, val_wdl, temperature),
                "endgame_after": _bucket_metrics(val_logits, val_wdl, val_mats, temperature,
                                                 val_mats <= 22),
            },
            "test": {},
        }
        for set_name, (logits, wdl, mats) in model_tests.items():
            result["test"][set_name] = {
                "before": metrics(logits, wdl, 1.0),
                "after": metrics(logits, wdl, temperature),
                "endgame_before": _bucket_metrics(logits, wdl, mats, 1.0, mats <= 22),
                "endgame_after": _bucket_metrics(logits, wdl, mats, temperature, mats <= 22),
            }
        if entry.get("out"):
            data = np.load(src)
            out = REPO / entry["out"]
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, **scale_export(data, temperature))
            result["out"] = entry["out"]
            result["out_sha256"] = _sha(out)
        report["models"][name] = result
        tv = result["val"]
        print(f"[{name}] T={temperature:.4f} val CE {tv['before']['ce']:.4f}->{tv['after']['ce']:.4f}", flush=True)
        for set_name, r in result["test"].items():
            print(f"  {set_name}: CE {r['before']['ce']:.4f}->{r['after']['ce']:.4f} "
                  f"ECE {r['before']['ece15']:.4f}->{r['after']['ece15']:.4f} "
                  f"draw {r['before']['draw_pred_rate']:.3f}->{r['after']['draw_pred_rate']:.3f}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((REPO / args.config).read_text())
    report = run(cfg)
    out = REPO / cfg.get("output", "artifacts/phase10/calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
