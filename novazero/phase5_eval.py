"""Phase 5 evaluator: frozen-test metrics, calibration, and sealed-set policy agreement.

Evaluates exported models (NPZ) with a numpy forward pass that matches NovaNet and the
native library (clamped ReLU 0..1). Legacy 40961-feature models use the v1 feature
layout; 41601-feature models use the corrected v2 layout.

Usage: python -m novazero.phase5_eval --config configs/phase5_eval.yaml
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


def _fen(value) -> str:
    return value.decode() if isinstance(value, (bytes, bytearray, np.bytes_)) else str(value)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def load_export(path: str | Path) -> dict:
    z = np.load(path)
    return {k: z[k].astype(np.float32) for k in z.files}


def pad_features(rows: list[list[int]], pad_feature: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    widths = [len(r) for r in rows]
    max_len = max(widths) if widths else 1
    width = max(width, max_len)
    arr = np.full((len(rows), width), pad_feature, dtype=np.uint16)
    for i, r in enumerate(rows):
        arr[i, :len(r)] = r
    return arr, np.asarray(widths, dtype=np.int64)


def forward(model: dict, feats: np.ndarray, lengths: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    emb = model["emb"]
    n_rows, hidden = emb.shape
    n = feats.shape[0]
    out_wdl = np.zeros((n, model["w_wdl"].shape[1]), dtype=np.float32)
    out_pol = np.zeros((n, model["w_pol"].shape[1]), dtype=np.float32)
    b0, w1, b1 = model["b0"], model["w1"], model["b1"]
    w_wdl, b_wdl, w_pol, b_pol = model["w_wdl"], model["b_wdl"], model["w_pol"], model["b_pol"]
    for start in range(0, n, batch):
        stop = min(n, start + batch)
        acc = np.repeat(b0[None, :], stop - start, axis=0).astype(np.float32)
        for i in range(start, stop):
            row = feats[i, :lengths[i]]
            row = row[row < n_rows - 1]
            if row.size:
                acc[i - start] += emb[row].sum(axis=0)
        h = np.clip(acc, 0.0, 1.0)
        h2 = np.clip(h @ w1 + b1, 0.0, 1.0)
        out_wdl[start:stop] = h2 @ w_wdl + b_wdl
        out_pol[start:stop] = h2 @ w_pol + b_pol
    return out_wdl, out_pol


def _ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(conf)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece) if total else 0.0


def _wdl_rank(wdl: np.ndarray) -> np.ndarray:
    return wdl.argmax(axis=1)


def evaluate_wdl(model: dict, feats: np.ndarray, lengths: np.ndarray, wdl_target: np.ndarray) -> dict:
    logits, _ = forward(model, feats, lengths)
    logp = _log_softmax(logits)
    probs = _softmax(logits)
    ce = -(wdl_target * logp).sum(axis=1)
    brier = ((probs - wdl_target) ** 2).sum(axis=1)
    correct = (_wdl_rank(logits) == _wdl_rank(wdl_target)).astype(np.float32)
    conf = probs.max(axis=1)
    prior = wdl_target.mean(axis=0)
    uniform_ce = float(-(wdl_target * np.log(np.clip(prior, 1e-9, 1.0))).sum(axis=1).mean())
    return {
        "n": int(len(wdl_target)),
        "wdl_logloss": float(ce.mean()),
        "wdl_brier": float(brier.mean()),
        "wdl_accuracy": float(correct.mean()),
        "wdl_ece15": _ece(conf, correct),
        "train_split_prior_logloss": uniform_ce,
        "wdl_distribution_mean": [float(x) for x in prior],
    }


def evaluate_policy(model: dict, feats: np.ndarray, lengths: np.ndarray,
                    pol_idx: np.ndarray, pol_prob: np.ndarray, pol_len: np.ndarray) -> dict:
    _, logits = forward(model, feats, lengths)
    n, m = pol_idx.shape
    cols = np.arange(m)[None, :]
    valid = cols < pol_len[:, None]
    masked = np.where(valid, pol_idx, 0)
    gathered = np.take_along_axis(logits, masked.astype(np.int64), axis=1)
    gathered = np.where(valid, gathered, -1e30)
    logp = _log_softmax(gathered)
    prob_weight = pol_prob * valid
    ce = -(prob_weight * logp * valid).sum(axis=1)
    has_move = pol_len > 0
    ce = ce[has_move]
    target = np.argmax(prob_weight, axis=1)
    target_logit = np.take_along_axis(gathered, target[:, None], axis=1)[:, 0]
    rank = (gathered > target_logit[:, None]).sum(axis=1)
    top1 = ((rank == 0) & has_move).sum() / max(has_move.sum(), 1)
    top3 = ((rank < 3) & has_move).sum() / max(has_move.sum(), 1)
    legal_mass = np.exp(logp).sum(axis=1)
    return {
        "n": int(has_move.sum()),
        "policy_ce": float(ce.mean()),
        "policy_top1": float(top1),
        "policy_top3": float(top3),
        "mean_legal_moves": float(pol_len[has_move].mean()),
        "mean_prob_mass_on_legal": float(legal_mass[has_move].mean()),
    }


def evaluate_sealed(model: dict, sealed: dict, rows: list[list[int]]) -> dict:
    feats, lengths = pad_features(rows, 0, width=64)
    _, logits = forward(model, feats, lengths)
    offs = sealed["legal_offsets"]
    legal_idx = sealed["legal_idx"]
    move_idx = sealed["move_idx"]
    ce_sum = 0.0
    top1 = top3 = 0
    uniform_top1 = 0.0
    count = 0
    for i in range(len(move_idx)):
        lo, hi = int(offs[i]), int(offs[i + 1])
        if hi <= lo:
            continue
        legal = legal_idx[lo:hi].astype(np.int64)
        lg = logits[i, legal]
        lp = _log_softmax(lg)
        target = int(move_idx[i])
        pos = np.where(legal == target)[0]
        if pos.size == 0:
            continue
        t = int(pos[0])
        ce_sum += float(-lp[t])
        rank = int((lg > lg[t]).sum())
        top1 += rank == 0
        top3 += rank < 3
        uniform_top1 += 1.0 / (hi - lo)
        count += 1
    return {
        "n": count,
        "policy_ce": ce_sum / max(count, 1),
        "policy_top1": top1 / max(count, 1),
        "policy_top3": top3 / max(count, 1),
        "uniform_legal_top1": uniform_top1 / max(count, 1),
    }


def run(config: dict) -> dict:
    data_dir = Path(config["data_dir"])
    test = np.load(data_dir / "test.npz")
    sealed = np.load(config["sealed_npz"])
    sealed_fens = [_fen(f) for f in sealed["fens"]]
    # Integrity: stored v2 features must equal features_chess_v2 recomputed from the FEN.
    rng = np.random.default_rng(0)
    sample = rng.choice(len(test["fens"]), size=min(200, len(test["fens"])), replace=False)
    mismatch = 0
    for i in sample:
        recomputed = sorted(features_chess_v2(chess.Board(_fen(test["fens"][i]))))
        stored = sorted(int(x) for x in test["features"][i, :int(test["feat_len"][i])])
        mismatch += recomputed != stored

    legacy_rows = {i: features_chess(chess.Board(fen)) for i, fen in enumerate(sealed_fens)}
    v2_rows = {i: features_chess_v2(chess.Board(fen)) for i, fen in enumerate(sealed_fens)}
    rows_policy_on = config.get("policy_on", [])
    report = {
        "data_dir": str(data_dir),
        "sealed_npz": config["sealed_npz"],
        "integrity": {"feature_samples_checked": int(len(sample)), "mismatches": int(mismatch)},
        "frozen_test": {},
        "sealed_policy": {},
    }
    for entry in config["models"]:
        model = load_export(entry["export"])
        n_rows = model["emb"].shape[0]
        is_v2 = n_rows >= NUM_FEATURES_V2
        version = "v2" if is_v2 else "v1_legacy"
        if is_v2:
            feats = test["features"].astype(np.int64)
            lengths = test["feat_len"].astype(np.int64)
            sealed_rows = [v2_rows[i] for i in range(len(sealed_fens))]
        else:
            legacy_test = [features_chess(chess.Board(_fen(f))) for f in test["fens"]]
            feats, lengths = pad_features(legacy_test, 0, width=32)
            sealed_rows = [legacy_rows[i] for i in range(len(sealed_fens))]
        wdl_metrics = evaluate_wdl(model, feats, lengths, test["wdl"].astype(np.float32))
        pol_metrics = None
        if entry["name"] in rows_policy_on:
            pol_metrics = evaluate_policy(model, feats, lengths, test["pol_idx"].astype(np.int64),
                                          test["pol_prob"].astype(np.float32), test["pol_len"].astype(np.int64))
        sealed_metrics = evaluate_sealed(model, sealed, sealed_rows)
        report["frozen_test"][entry["name"]] = {
            "export": entry["export"], "feature_version": version, "emb_rows": int(n_rows),
            "hidden": int(model["emb"].shape[1]),
            "wdl": wdl_metrics, "policy": pol_metrics,
        }
        report["sealed_policy"][entry["name"]] = {
            "export": entry["export"], "feature_version": version, **sealed_metrics,
        }
        print(f"[{entry['name']}] test wdl_ce={wdl_metrics['wdl_logloss']:.4f} "
              f"brier={wdl_metrics['wdl_brier']:.4f} acc={wdl_metrics['wdl_accuracy']:.3f} "
              f"ece={wdl_metrics['wdl_ece15']:.3f}"
              + (f" pol_ce={pol_metrics['policy_ce']:.4f} top1={pol_metrics['policy_top1']:.3f} "
                 f"top3={pol_metrics['policy_top3']:.3f}" if pol_metrics else "")
              + f" | sealed ce={sealed_metrics['policy_ce']:.4f} top1={sealed_metrics['policy_top1']:.3f} "
              f"top3={sealed_metrics['policy_top3']:.3f}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    report = run(cfg)
    out = Path(cfg.get("output", "artifacts/phase5/eval/model_eval.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
