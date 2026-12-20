"""Post-hoc WDL temperature calibration fit on the validation split.

Scales the exported WDL head by 1/T so softmax probabilities and the native cp mapping
(nnue.hpp wdl_to_cp) are calibrated. Policy weights and embeddings are untouched.

Usage: python -m novazero.phase5_calibrate --config configs/phase5_calibrate.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .phase5_eval import _log_softmax, forward, load_export


def _ce(logits: np.ndarray, target: np.ndarray, temperature: float) -> float:
    logp = _log_softmax(logits / temperature)
    return float(-(target * logp).sum(axis=1).mean())


def fit_temperature(logits: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    grid = np.exp(np.linspace(-1.5, 2.0, 701))
    values = [(_ce(logits, target, float(t)), float(t)) for t in grid]
    best_ce, best_t = min(values)
    # local refinement around the grid optimum
    fine = np.linspace(best_t * 0.96, best_t * 1.04, 161)
    for t in fine:
        c = _ce(logits, target, float(t))
        if c < best_ce:
            best_ce, best_t = c, float(t)
    return best_t, best_ce


def run(config: dict) -> dict:
    val = np.load(config["val_npz"])
    val_feats = val["features"].astype(np.int64)
    val_lens = val["feat_len"].astype(np.int64)
    val_target = val["wdl"].astype(np.float32)
    test = np.load(config["test_npz"])
    test_feats = test["features"].astype(np.int64)
    test_lens = test["feat_len"].astype(np.int64)
    test_target = test["wdl"].astype(np.float32)
    report = {"val_npz": config["val_npz"], "test_npz": config["test_npz"], "models": {}}
    for entry in config["models"]:
        name = entry["name"]
        src = Path(entry["src"])
        out = Path(entry["out"])
        model = load_export(src)
        val_logits, _ = forward(model, val_feats, val_lens)
        temperature, val_ce_after = fit_temperature(val_logits, val_target)
        val_ce_before = _ce(val_logits, val_target, 1.0)
        test_logits, _ = forward(model, test_feats, test_lens)
        test_ce_before = _ce(test_logits, test_target, 1.0)
        test_ce_after = _ce(test_logits, test_target, temperature)
        scaled = dict(model)
        scaled["w_wdl"] = model["w_wdl"] / temperature
        scaled["b_wdl"] = model["b_wdl"] / temperature
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **scaled)
        report["models"][name] = {
            "src": str(src), "out": str(out),
            "temperature": temperature,
            "val_ce_before": val_ce_before, "val_ce_after": val_ce_after,
            "test_ce_before": test_ce_before, "test_ce_after": test_ce_after,
        }
        print(f"[{name}] T={temperature:.3f} val_ce {val_ce_before:.4f}->{val_ce_after:.4f} "
              f"test_ce {test_ce_before:.4f}->{test_ce_after:.4f}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    report = run(cfg)
    out = Path(cfg.get("output", "artifacts/phase5/eval/calibration.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
