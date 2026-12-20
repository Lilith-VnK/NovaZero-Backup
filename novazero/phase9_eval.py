"""Phase 9 evaluator comparison: accuracy by material bucket, size, latency.

Evaluates the Phase 9 model variants (shared/phase2/piece4/gate) plus the Phase 7
experimental candidate and the Phase 5 official evaluator on frozen eval sets
(v4_test, gm_v3_test) overall and per material-phase bucket. All inference runs
through the numpy `ModelEvaluator` path actually used inside the searcher, so the
latency numbers are the deployment numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import board as B
from .data import load_split
from .model_eval import ModelEvaluator
from .phase_signal import (ENDGAME_MATERIAL, MAX_MATERIAL, material_points,
                           material_array, piece4_array, phase2_array)

REPO = Path(__file__).resolve().parents[1]

MODELS = {
    "phase5_official": "release/NovaZero2_GMStyle/weights/nnue_primary.npz",
    "phase7_h64": "artifacts/phase7/models/union_h64_selwdl/model_export.npz",
    "phase7_candidate": "artifacts/phase7/models/union_h64_selwdl_draw05/model_export.npz",
    "p9_shared": "artifacts/phase9/models/shared/model_export.npz",
    "p9_phase2": "artifacts/phase9/models/phase2/model_export.npz",
    "p9_piece4": "artifacts/phase9/models/piece4/model_export.npz",
    "p9_gate": "artifacts/phase9/models/gate/model_export.npz",
    "p9_gate_draw05": "artifacts/phase9/models/gate_draw05/model_export.npz",
}

EVAL_SETS = {
    "v4_test": "artifacts/phase5/data_gm_v4/test.npz",
    "gm_v3_test": "artifacts/phase6/gm_broadcast_v3/test.npz",
}


def ece15(probs: np.ndarray, labels: np.ndarray) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    total = float(len(conf))
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            e += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return e * (len(conf) / total)


def evaluate_split(ev: ModelEvaluator, features: np.ndarray, feat_len: np.ndarray,
                   wdl: np.ndarray, fens: np.ndarray) -> dict:
    mats = material_array(fens)
    labels = wdl.argmax(axis=1)
    rows = []
    n = features.shape[0]
    # The npz stores flattened features + feat_len.
    off = 0
    probs = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        k = int(feat_len[i])
        feats = [int(v) for v in features[i, :k]]
        off += k
        wdl_p, _ = ev.forward_features(feats, material=int(mats[i]))
        probs[i] = wdl_p
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    overall = {
        "n": int(n),
        "top1": float(correct.mean()),
        "ce": float(-np.log(np.clip(probs[np.arange(n), labels], 1e-9, 1.0)).mean()),
        "brier": float(((probs - wdl) ** 2).sum(axis=1).mean()),
        "ece15": ece15(probs, labels),
        "draw_pred_rate": float(probs[:, 1].mean()),
    }
    buckets = {}
    # phase2 bucket
    m_end = mats <= ENDGAME_MATERIAL
    for name, mask in (("endgame", m_end), ("rest", ~m_end)):
        if mask.sum() >= 30:
            buckets[f"phase2_{name}"] = _bucket_stats(mask, correct, labels, probs, wdl)
    # 4-bucket piece-count signal
    edges = [0, 22, 44, 62, 78]
    names = ["m_le22", "m_23_44", "m_45_62", "m_63_78"]
    for bi in range(4):
        mask = (mats > edges[bi]) & (mats <= edges[bi + 1])
        if mask.sum() >= 30:
            buckets[f"piece4_{names[bi]}"] = _bucket_stats(mask, correct, labels, probs, wdl)
    return {"overall": overall, "buckets": buckets}


def _bucket_stats(mask, correct, labels, probs, wdl) -> dict:
    idx = np.where(mask)[0]
    return {
        "n": int(mask.sum()),
        "top1": float(correct[idx].mean()),
        "ce": float(-np.log(np.clip(probs[idx, labels[idx]], 1e-9, 1.0)).mean()),
        "brier": float(((probs[idx] - wdl[idx]) ** 2).sum(axis=1).mean()),
    }


def latency(ev: ModelEvaluator, fens: list[str], repeats: int = 3) -> dict:
    boards = [B.Board(f) for f in fens]
    for _ in range(50):
        ev.wdl(boards[0])
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for bd in boards:
            ev.wdl(bd)
        times.append((time.perf_counter() - t0) / len(boards) * 1e6)
    return {"us_per_eval": float(min(times)), "positions": len(boards)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/phase9/evaluator_comparison.json")
    args = ap.parse_args()

    results = {"models": {}, "endgame_material": ENDGAME_MATERIAL,
               "max_material": MAX_MATERIAL, "eval_sets": {}}
    for set_name, set_path in EVAL_SETS.items():
        z = load_split(str(Path(set_path).parent), Path(set_path).stem)
        results["eval_sets"][set_name] = {
            "n": int(z["features"].shape[0]),
            "sha256": hashlib.sha256(Path(set_path).read_bytes()).hexdigest(),
        }
    for name, path in MODELS.items():
        full = REPO / path
        if not full.exists():
            results["models"][name] = {"error": f"missing {path}"}
            continue
        ev = ModelEvaluator(str(full))
        entry = {"weights_path": path,
                 "params": int(ev.emb.size + ev.w1.size + sum(w.size for w in ev.w_wdl) + ev.w_pol.size),
                 "export_bytes": int(full.stat().st_size),
                 "wdl_experts": ev.wdl_experts, "gated": ev.gated,
                 "feature_version": ev.feature_version}
        for set_name, set_path in EVAL_SETS.items():
            z = load_split(str(Path(set_path).parent), Path(set_path).stem)
            entry[set_name] = evaluate_split(ev, z["features"], z["feat_len"],
                                             z["wdl"], z["fens"])
        probe = [B.START_FEN,
                 "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                 "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1"]
        entry["latency"] = latency(ev, probe)
        results["models"][name] = entry

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"wrote {out}")

    hdr = f"{'model':<16} {'set':<12} {'top1':>7} {'ce':>7} {'ece15':>7} {'us':>7} {'end_top1':>9} {'n_end':>7}"
    print(hdr)
    for name, entry in results["models"].items():
        if "error" in entry:
            print(f"{name:<16} {entry['error']}")
            continue
        for set_name in EVAL_SETS:
            o = entry[set_name]["overall"]
            b = entry[set_name]["buckets"].get("phase2_endgame", {})
            print(f"{name:<16} {set_name:<12} {o['top1']:>7.4f} {o['ce']:>7.4f} "
                  f"{o['ece15']:>7.4f} {entry['latency']['us_per_eval']:>7.1f} "
                  f"{b.get('top1', float('nan')):>9.4f} {b.get('n', 0):>7d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
