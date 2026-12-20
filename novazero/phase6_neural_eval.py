"""Phase 6 neural evaluation: calibrated WDL, policy, and per-purpose slices.

Temperature is fitted on each domain's validation split and applied once to its test
split. The sealed test set is never read here.

Usage: python3 -m novazero.phase6_neural_eval --config configs/phase6_neural_eval.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import numpy as np
import yaml

from .features import NUM_FEATURES_V2
from .gm_data import features_chess_v2
from .human_data import features_chess
from .phase5_calibrate import _ce, fit_temperature
from .phase5_eval import _ece, _fen, _log_softmax, _softmax, evaluate_policy, forward, load_export, pad_features

PURPOSE_BITS = {"positional": 1, "tactical": 2, "strategic": 4, "gm_style": 8, "policy": 16, "wdl": 32}
TC_NAMES = ["classical", "rapid", "blitz", "bullet", "unspecified"]


def fit_temperature_wide(logits: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Temperature fit with a golden-section search so mismatched-domain logits can flatten fully."""
    lo, hi = 0.05, 1e4
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = np.log(lo), np.log(hi)
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = _ce(logits, target, float(np.exp(c))), _ce(logits, target, float(np.exp(d)))
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _ce(logits, target, float(np.exp(c)))
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _ce(logits, target, float(np.exp(d)))
    t = float(np.exp((a + b) / 2.0))
    return t, _ce(logits, target, t)


def _wdl_metrics(logits: np.ndarray, target: np.ndarray, temperature: float) -> dict:
    logp = _log_softmax(logits / temperature)
    probs = _softmax(logits / temperature)
    ce = -(target * logp).sum(axis=1)
    correct = (logits.argmax(axis=1) == target.argmax(axis=1)).astype(np.float32)
    conf = probs.max(axis=1)
    return {
        "n": int(len(target)),
        "ce": float(ce.mean()),
        "brier": float(((probs - target) ** 2).sum(axis=1).mean()),
        "accuracy": float(correct.mean()),
        "ece15": _ece(conf, correct),
    }


def _policy_metrics(logits: np.ndarray, pol_idx: np.ndarray, pol_prob: np.ndarray, pol_len: np.ndarray, mask=None) -> dict:
    if mask is not None:
        logits = logits[mask]
        pol_idx = pol_idx[mask]
        pol_prob = pol_prob[mask]
        pol_len = pol_len[mask]
    has = pol_len > 0
    if not has.any():
        return {"n": 0}
    cols = np.arange(pol_idx.shape[1])[None, :]
    valid = cols < pol_len[:, None]
    gathered = np.take_along_axis(logits, np.where(valid, pol_idx, 0).astype(np.int64), axis=1)
    gathered = np.where(valid, gathered, -1e30)
    logp = _log_softmax(gathered)
    prob_weight = pol_prob * valid
    ce = -(prob_weight * logp * valid).sum(axis=1)[has]
    target = np.argmax(prob_weight, axis=1)
    target_logit = np.take_along_axis(gathered, target[:, None], axis=1)[:, 0]
    rank = (gathered > target_logit[:, None]).sum(axis=1)
    return {
        "n": int(has.sum()),
        "policy_ce": float(ce.mean()),
        "policy_top1": float(((rank == 0) & has).sum() / has.sum()),
        "policy_top3": float(((rank < 3) & has).sum() / has.sum()),
        "policy_top5": float(((rank < 5) & has).sum() / has.sum()),
        "mean_legal_moves": float(pol_len[has].mean()),
    }


def _slices(z, mask_len: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if "purpose_mask" in z.files:
        pm = z["purpose_mask"]
        for name, bit in PURPOSE_BITS.items():
            out["purpose_" + name] = (pm & bit) > 0
    if "opening" in z.files:
        opening = z["opening"].astype(bool)
        endgame = z["endgame"].astype(bool)
        out["phase_opening"] = opening
        out["phase_endgame"] = endgame
        out["phase_middlegame"] = ~opening & ~endgame
    if "tc_class" in z.files:
        tc = z["tc_class"]
        for i, name in enumerate(TC_NAMES):
            out["tc_" + name] = tc == i
    if "ply" in z.files:
        ply = z["ply"]
        out["ply_0_15"] = ply < 16
        out["ply_16_39"] = (ply >= 16) & (ply < 40)
        out["ply_40_79"] = (ply >= 40) & (ply < 80)
        out["ply_80_plus"] = ply >= 80
    return {k: v for k, v in out.items() if 0 < int(v.sum()) <= mask_len}


def _load_domain_arrays(domain: dict, split: str) -> dict:
    z = np.load(domain[split])
    out = {
        "wdl": z["wdl"].astype(np.float32),
        "fens": [_fen(f) for f in z["fens"]],
        "raw": z,
    }
    if "pol_idx" in z.files:
        out["pol_idx"] = z["pol_idx"].astype(np.int64)
        out["pol_prob"] = z["pol_prob"].astype(np.float32)
        out["pol_len"] = z["pol_len"].astype(np.int64)
    return out


def _features_for(model: dict, arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    n_rows = model["emb"].shape[0]
    z = arrays["raw"]
    if n_rows >= NUM_FEATURES_V2:
        if "features" in z.files and n_rows >= int(z["features"].max()) + 1:
            return z["features"].astype(np.int64), z["feat_len"].astype(np.int64)
        rows = [features_chess_v2(chess.Board(f)) for f in arrays["fens"]]
        return pad_features(rows, NUM_FEATURES_V2, width=64)
    rows = [features_chess(chess.Board(f)) for f in arrays["fens"]]
    return pad_features(rows, 0, width=32)


def _eval_split(model: dict, arrays: dict, temperature: float, slices: dict) -> dict:
    feats, lengths = _features_for(model, arrays)
    logits, pol_logits = forward(model, feats, lengths)
    out = {
        "wdl_raw": _wdl_metrics(logits, arrays["wdl"], 1.0),
        "wdl_calibrated": _wdl_metrics(logits, arrays["wdl"], temperature),
    }
    if "pol_idx" in arrays:
        out["policy"] = _policy_metrics(pol_logits, arrays["pol_idx"], arrays["pol_prob"], arrays["pol_len"])
        out["slice_calibrated_wdl_ce"] = {}
        out["slice_policy_top1"] = {}
        n = len(arrays["wdl"])
        for name, mask in slices.items():
            if int(mask.sum()) < 30 or int(mask.sum()) > n:
                continue
            out["slice_calibrated_wdl_ce"][name] = _wdl_metrics(logits[mask], arrays["wdl"][mask], temperature)["ce"]
            out["slice_policy_top1"][name] = _policy_metrics(
                pol_logits, arrays["pol_idx"], arrays["pol_prob"], arrays["pol_len"], mask)["policy_top1"]
        out["slice_counts"] = {name: int(mask.sum()) for name, mask in slices.items()}
    return out


def run(config: dict) -> dict:
    report = {"config": config, "models": {}}
    domains = {name: {s: _load_domain_arrays(d, s) for s in ("val", "test")} for name, d in config["domains"].items()}
    slices = {
        name: {s: _slices(arrays[s]["raw"], len(arrays[s]["wdl"])) for s in ("val", "test")}
        for name, arrays in domains.items()
    }
    for entry in config["models"]:
        name = entry["name"]
        model = load_export(entry["export"])
        model_report = {
            "export": entry["export"],
            "hidden": int(model["emb"].shape[1]),
            "emb_rows": int(model["emb"].shape[0]),
            "domains": {},
        }
        for dname, arrays in domains.items():
            val_feats, val_lens = _features_for(model, arrays["val"])
            val_logits, _ = forward(model, val_feats, val_lens)
            temperature, val_ce_after = fit_temperature_wide(val_logits, arrays["val"]["wdl"])
            model_report["domains"][dname] = {
                "temperature": temperature,
                "val_ce_after": val_ce_after,
                "val": _eval_split(model, arrays["val"], temperature, slices[dname]["val"]),
                "test": _eval_split(model, arrays["test"], temperature, slices[dname]["test"]),
            }
            t = model_report["domains"][dname]
            print(f"[{name}/{dname}] T={temperature:.3f} "
                  f"val ce={t['val']['wdl_calibrated']['ce']:.4f} "
                  f"test ce={t['test']['wdl_calibrated']['ce']:.4f} "
                  f"test acc={t['test']['wdl_calibrated']['accuracy']:.4f} "
                  f"pol_top1={t['test'].get('policy', {}).get('policy_top1', float('nan')):.4f}",
                  flush=True)
        report["models"][name] = model_report
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    report = run(cfg)
    out = args.out or cfg["output"]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
