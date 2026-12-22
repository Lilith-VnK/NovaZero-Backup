"""Phase 9 neural-evaluator investigation: WDL calibration by phase, draw
prediction, endgame behaviour, and score stability across search depth/budget.

All metrics come from the frozen eval sets (v4_test, gm_v3_test) and the
deployment numpy evaluator; temperatures are fitted on the matching validation
split only, never on a test split. Writes artifacts/phase9/neural_investigation.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import native as N
from .data import load_split
from .model_eval import ModelEvaluator
from .phase_signal import material_array

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "phase5_official": "release/NovaZero2_GMStyle/weights/nnue_primary.npz",
    "phase7_candidate": "artifacts/phase7/models/union_h64_selwdl_draw05/model_export.npz",
    "p9_shared": "artifacts/phase9/models/shared/model_export.npz",
    "p9_phase2": "artifacts/phase9/models/phase2/model_export.npz",
    "p9_piece4": "artifacts/phase9/models/piece4/model_export.npz",
    "p9_gate": "artifacts/phase9/models/gate/model_export.npz",
    "p9_gate_draw05": "artifacts/phase9/models/gate_draw05/model_export.npz",
}

EVAL_SETS = {
    "v4_test": ("artifacts/phase5/data_gm_v4/test.npz", "artifacts/phase5/data_gm_v4/val.npz"),
    "gm_v3_test": ("artifacts/phase6/gm_broadcast_v3/test.npz", "artifacts/phase6/gm_broadcast_v3/val.npz"),
}

BUCKETS = (("endgame_le22", 0, 22), ("m_23_44", 23, 44), ("m_45_62", 45, 62), ("m_63_78", 63, 78))


def ece15(probs: np.ndarray, labels: np.ndarray) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            e += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return e


def _metrics(probs: np.ndarray, wdl: np.ndarray) -> dict:
    if len(probs) == 0:
        return {"n": 0}
    labels = wdl.argmax(axis=1)
    idx = np.arange(len(probs))
    pred = probs.argmax(axis=1)
    return {
        "n": int(len(probs)),
        "top1": float((pred == labels).mean()),
        "ce": float(-np.log(np.clip(probs[idx, labels], 1e-9, 1.0)).mean()),
        "brier": float(((probs - wdl) ** 2).sum(axis=1).mean()),
        "ece15": float(ece15(probs, labels)),
        "draw_pred_rate": float(probs[:, 1].mean()),
        "true_draw_rate": float((labels == 1).mean()),
        "pred_class_rate": [float((pred == c).mean()) for c in range(3)],
        "mean_max_prob": float(probs.max(axis=1).mean()),
    }


def apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(probs, 1e-9, 1.0)) / float(t)
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p


def ce_of(probs: np.ndarray, wdl: np.ndarray) -> float:
    labels = wdl.argmax(axis=1)
    return float(-np.log(np.clip(probs[np.arange(len(probs)), labels], 1e-9, 1.0)).mean())


def fit_temperature(val_probs: np.ndarray, val_wdl: np.ndarray) -> float:
    best_t, best_ce = 1.0, float("inf")
    for t in np.linspace(0.5, 2.5, 81):
        ce = ce_of(apply_temperature(val_probs, float(t)), val_wdl)
        if ce < best_ce:
            best_t, best_ce = float(t), ce
    return best_t


def predict(ev: ModelEvaluator, z: dict) -> np.ndarray:
    n = z["features"].shape[0]
    mats = material_array(z["fens"])
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        k = int(z["feat_len"][i])
        feats = [int(v) for v in z["features"][i, :k]]
        p, _ = ev.forward_features(feats, material=int(mats[i]))
        out[i] = p
    return out


def calibrate(ev: ModelEvaluator, test: dict, val: dict) -> dict:
    val_p = predict(ev, val)
    t = fit_temperature(val_p, val["wdl"])
    test_p = predict(ev, test)
    cal = apply_temperature(test_p, t)
    out = {
        "temperature_val": t,
        "val_ce_before": ce_of(val_p, val["wdl"]),
        "val_ce_after": ce_of(apply_temperature(val_p, t), val["wdl"]),
        "overall_raw": _metrics(test_p, test["wdl"]),
        "overall_cal": _metrics(cal, test["wdl"]),
        "buckets_raw": {},
        "buckets_cal": {},
        "ply_buckets_raw": {},
    }
    mats = material_array(test["fens"])
    for name, lo, hi in BUCKETS:
        mask = (mats >= lo) & (mats <= hi)
        if mask.sum():
            out["buckets_raw"][name] = _metrics(test_p[mask], test["wdl"][mask])
            out["buckets_cal"][name] = _metrics(cal[mask], test["wdl"][mask])
    ply = test["ply"].astype(np.float64)
    for name, lo, hi in (("opening", 0, 12), ("middlegame", 12, 36), ("endgame", 36, 10000)):
        mask = (ply >= lo) & (ply < hi)
        if mask.sum():
            out["ply_buckets_raw"][name] = _metrics(test_p[mask], test["wdl"][mask])
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def coherence(scores_a: np.ndarray, scores_b: np.ndarray) -> dict:
    if len(scores_a) < 3 or scores_a.std() == 0 or scores_b.std() == 0:
        return {"n": int(len(scores_a)), "rho": None}
    rho = float(np.corrcoef(_rank(scores_a), _rank(scores_b))[0, 1])
    delta = scores_b - scores_a
    flip = float((((scores_a > 50) & (scores_b < -50)) | ((scores_a < -50) & (scores_b > 50))).mean())
    return {
        "n": int(len(scores_a)),
        "spearman_rho": rho,
        "mean_abs_delta_cp": float(np.abs(delta).mean()),
        "median_abs_delta_cp": float(np.median(np.abs(delta))),
        "sign_agreement_strict": float((np.sign(scores_a) == np.sign(scores_b)).mean()),
        "large_swing_frac_gt300cp": float((np.abs(delta) > 300).mean()),
        "big_flip_frac": flip,
    }


def stability(model_path: str, positions: list[tuple[str, int]], depth_pairs, node_budgets) -> dict:
    N.load_model(str(ROOT / model_path))
    N.clear_model_second()
    samples = []
    for fen, mat in positions:
        rec = {"fen": fen, "material": mat}
        for d in sorted({d for pair in depth_pairs for d in pair}):
            rec[f"depth_{d}"] = N.search_fen(fen, max_depth=d)["score"]
        for nb in node_budgets:
            rec[f"nodes_{nb}"] = N.search_fen(fen, max_depth=64, node_limit=nb)["score"]
        samples.append(rec)
    out = {"depths": {}, "node_budgets": {}, "by_phase": {}}
    for a, b in depth_pairs:
        va = np.array([s[f"depth_{a}"] for s in samples], dtype=np.float64)
        vb = np.array([s[f"depth_{b}"] for s in samples], dtype=np.float64)
        out["depths"][f"d{a}_vs_d{b}"] = coherence(va, vb)
    for i in range(len(node_budgets) - 1):
        a, b = node_budgets[i], node_budgets[i + 1]
        va = np.array([s[f"nodes_{a}"] for s in samples], dtype=np.float64)
        vb = np.array([s[f"nodes_{b}"] for s in samples], dtype=np.float64)
        out["node_budgets"][f"n{a}_vs_n{b}"] = coherence(va, vb)
    for group, pred in (("endgame_le22", lambda m: m <= 22), ("non_endgame", lambda m: m > 22)):
        sub = [s for s in samples if pred(s["material"])]
        if len(sub) >= 3:
            a, b = depth_pairs[-1]
            va = np.array([s[f"depth_{a}"] for s in sub], dtype=np.float64)
            vb = np.array([s[f"depth_{b}"] for s in sub], dtype=np.float64)
            out["by_phase"][group] = coherence(va, vb)
        if sub:
            dmax = depth_pairs[-1][1]
            vals = np.array([s[f"depth_{dmax}"] for s in sub], dtype=np.float64)
            out.setdefault("phase_summary", {})[group] = {
                "n": len(sub), "mean_score_cp": float(vals.mean()),
                "std_score_cp": float(vals.std()),
                "positive_frac": float((vals > 0).mean()),
            }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/phase9/neural_investigation.json")
    ap.add_argument("--skip-calibration", action="store_true")
    ap.add_argument("--skip-stability", action="store_true")
    ap.add_argument("--stability-positions", type=int, default=30)
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args(argv)
    selected = list(args.models or MODELS)
    unknown = [m for m in selected if m not in MODELS]
    if unknown:
        ap.error(f"unknown model(s): {', '.join(unknown)}")
    t0 = time.time()
    rep = {
        "phase": 9,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "buckets": {name: [lo, hi] for name, lo, hi in BUCKETS},
        "calibration": {},
        "stability": {},
    }
    test_sets = {name: load_split(str((ROOT / p).parent), Path(p).stem)
                 for name, (p, _) in EVAL_SETS.items()}
    val_sets = {name: load_split(str((ROOT / v).parent), Path(v).stem)
                for name, (_, v) in EVAL_SETS.items()}
    if not args.skip_calibration:
        for mname in selected:
            mpath = MODELS[mname]
            if not (ROOT / mpath).exists():
                rep["calibration"][mname] = {"missing": mpath}
                continue
            ev = ModelEvaluator(str(ROOT / mpath))
            entry = {"weights_path": mpath, "wdl_experts": ev.wdl_experts, "gated": ev.gated}
            for sname in EVAL_SETS:
                entry[sname] = calibrate(ev, test_sets[sname], val_sets[sname])
                o = entry[sname]["overall_raw"]
                print(f"[calib] {mname:<16} {sname:<11} top1={o['top1']:.4f} ce={o['ce']:.4f} "
                      f"ece={o['ece15']:.4f} T={entry[sname]['temperature_val']:.2f} "
                      f"draw_pred={o['draw_pred_rate']:.3f} true_draw={o['true_draw_rate']:.3f}",
                      flush=True)
            rep["calibration"][mname] = entry

    if not args.skip_stability:
        z = test_sets["gm_v3_test"]
        mats = material_array(z["fens"])
        rng = np.random.default_rng(202609)
        per_bucket = max(1, args.stability_positions // len(BUCKETS))
        chosen = []
        for name, lo, hi in BUCKETS:
            idx = np.where((mats >= lo) & (mats <= hi))[0]
            if len(idx):
                pick = rng.choice(idx, size=min(per_bucket, len(idx)), replace=False)
                chosen.extend((str(z["fens"][i]), int(mats[i])) for i in sorted(pick))
        depth_pairs = [(4, 6), (6, 8), (4, 8)]
        node_budgets = [200, 800, 3200]
        rep["stability_positions"] = len(chosen)
        rep["depth_pairs"] = depth_pairs
        rep["node_budgets"] = node_budgets
        for mname in selected:
            mpath = MODELS[mname]
            if not (ROOT / mpath).exists():
                continue
            rep["stability"][mname] = stability(mpath, chosen, depth_pairs, node_budgets)
            v = rep["stability"][mname]["depths"]["d4_vs_d8"]
            print(f"[stab] {mname:<16} d4_vs_d8 rho={v.get('spearman_rho')} "
                  f"mean|d|={v.get('mean_abs_delta_cp', float('nan')):.1f} "
                  f"flip={v.get('big_flip_frac', float('nan')):.3f}", flush=True)

    rep["elapsed_sec"] = round(time.time() - t0, 1)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"wrote {args.out} elapsed={rep['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
