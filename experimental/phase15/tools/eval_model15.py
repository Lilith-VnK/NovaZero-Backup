"""NovaZero Phase 15: offline evaluation of any NZ15NNU1 / legacy hybrid model.

Reports val and frozen test metrics (MAE, RMSE, Pearson, sign accuracy, per-phase MAE),
calibration slope, hidden-neuron utilisation and prediction spread. Writes JSON to
artifacts/phase15/eval/<name>.json.

Usage:
  python3 -m experimental.phase15.tools.eval_model15 --model artifacts/phase15/models/<name>/nnue.nz15
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from experimental.phase15.tools import features15 as F15

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/phase15/eval"
VAL = ROOT / "artifacts/phase14/datasets/frozen_deep/val.npz"
VAL_FEATS = ROOT / "artifacts/phase14/features/hybrid_val_n18871.npy"
TESTS = {
    "test_v4": ROOT / "artifacts/phase14/datasets/frozen_deep/test_v4.npz",
    "test_b3": ROOT / "artifacts/phase14/datasets/frozen_deep/test_b3.npz",
    "test_b4_clean": ROOT / "artifacts/phase14/datasets/frozen_deep/test_b4_clean.npz",
}


def load_model(path: Path) -> dict:
    raw = path.read_bytes()
    magic = raw[:8].decode("latin1")
    ver, in_size, h, h2 = struct.unpack_from("<4i", raw, 8)
    scale = struct.unpack_from("<f", raw, 24)[0]
    off = 28
    if magic == "NZ15NNU1":
        act, layout = struct.unpack_from("<2i", raw, off)
        off += 8
    else:
        act = 0
        layout = 0 if in_size == F15.LEGACY_IN else -1
    def take(n):
        nonlocal off
        a = np.frombuffer(raw, dtype="<f4", count=n, offset=off)
        off += 4 * n
        return a
    w = {"magic": magic, "in_size": in_size, "hidden": h, "hidden2": h2, "scale": float(scale),
         "act": act, "layout": layout,
         "emb": take(in_size * h).reshape(in_size, h), "b0": take(h), "w1": take(h2 * h).reshape(h2, h),
         "b1": take(h2), "w2": take(h2), "b2": float(take(1)[0])}
    w["params"] = int(w["emb"].size + w["b0"].size + w["w1"].size + w["b1"].size + w["w2"].size + 1)
    return w


def act_np(x: np.ndarray, act: int) -> np.ndarray:
    if act == 1:
        return np.clip(x, 0.0, 1.0)
    if act == 2:
        c = np.clip(x, 0.0, 1.0)
        return c * c
    return np.maximum(x, 0.0)


def forward(w: dict, x: np.ndarray, chunk: int = 8192):
    n = len(x)
    in_size, h, h2, act = w["in_size"], w["hidden"], w["hidden2"], w["act"]
    emb = w["emb"]
    pred = np.empty(n, dtype=np.float32)
    h1_all = np.empty((n, h), dtype=np.float32)
    h2_all = np.empty((n, h2), dtype=np.float32)
    for s in range(0, n, chunk):
        idx = np.asarray(x[s:s + chunk]).astype(np.int64)
        valid = idx < in_size
        safe = np.where(valid, idx, 0)
        acc = emb[safe].sum(axis=1)
        nv = valid.sum(axis=1, keepdims=True)
        if (nv < idx.shape[1]).any():
            acc -= emb[0][None, :] * (idx.shape[1] - nv)
        h1 = act_np(acc + w["b0"], act)
        h2 = act_np(h1 @ w["w1"].T + w["b1"], act)
        pred[s:s + chunk] = (h2 @ w["w2"] + w["b2"]) * w["scale"]
        h1_all[s:s + chunk] = h1
        h2_all[s:s + chunk] = h2
    return pred, h1_all, h2_all


def metrics(pred, cp, phase=None):
    err = pred.astype(np.float64) - cp.astype(np.float64)
    r = {"n": int(len(cp)), "mae_cp": round(float(np.abs(err).mean()), 2),
         "rmse_cp": round(float(np.sqrt((err ** 2).mean())), 2),
         "bias_cp": round(float(err.mean()), 2),
         "pearson": round(float(np.corrcoef(pred, cp)[0, 1]), 4),
         "sign_accuracy": round(float(((pred > 0) == (cp > 0)).mean()), 4)}
    if phase is not None:
        r["phases"] = {}
        for ph, nm in ((0, "opening"), (1, "middlegame"), (2, "endgame")):
            m = phase == ph
            if m.sum():
                e = err[m]
                r["phases"][nm] = {"n": int(m.sum()), "mae_cp": round(float(np.abs(e).mean()), 2),
                                   "pearson": round(float(np.corrcoef(pred[m], cp[m])[0, 1]), 4)}
    return r


def features_for(layout: int, npz: dict, tag: str, source: Path):
    n = len(npz["fens"])
    if layout == 0:
        p = ROOT / f"artifacts/phase14/features/hybrid_{tag}_n{n}.npy"
        return np.load(p)
    if layout in (1, 2):
        a, b = F15.load_shared_features(npz["fens"], tag, source)
        return a if layout == 1 else b
    raise ValueError(f"unsupported layout {layout}")


def evaluate(model_path: Path, name: str | None = None) -> dict:
    model_path = model_path.resolve()
    w = load_model(model_path)
    name = name or model_path.parent.name
    va = np.load(VAL, allow_pickle=True)
    x = features_for(w["layout"], va, "val", VAL)
    cp = np.clip(va["cp"].astype(np.float32), -2000, 2000)
    pred, h1, h2 = forward(w, x)
    m = metrics(pred, cp, va["phase"])
    slope, intercept = np.polyfit(pred.astype(np.float64), cp.astype(np.float64), 1)
    qs = np.quantile(pred, np.linspace(0, 1, 11))
    bins = []
    for i in range(10):
        sel = (pred >= qs[i]) & (pred <= qs[i + 1] if i == 9 else pred < qs[i + 1])
        if sel.sum():
            bins.append({"pred_mean": round(float(pred[sel].mean()), 1),
                         "target_mean": round(float(cp[sel].mean()), 1),
                         "mae": round(float(np.abs(pred[sel] - cp[sel]).mean()), 1), "n": int(sel.sum())})
    tests = {}
    for t, p in TESTS.items():
        d = np.load(p, allow_pickle=True)
        xt = features_for(w["layout"], d, "test", p)
        pt, _, _ = forward(w, xt)
        tests[t] = metrics(pt, np.clip(d["cp"].astype(np.float32), -2000, 2000), d["phase"])
    out = {
        "name": name, "model_path": str(model_path.relative_to(ROOT)),
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "magic": w["magic"], "layout": w["layout"], "act": w["act"], "in_size": w["in_size"],
        "hidden": w["hidden"], "hidden2": w["hidden2"], "params": w["params"], "scale": w["scale"],
        "val": m, "tests": tests,
        "calibration": {"slope": round(float(slope), 4), "intercept": round(float(intercept), 2), "bins": bins},
        "hidden_utilisation": {
            "h1_dead_fraction": round(float((h1.max(axis=0) == 0).mean()), 4),
            "h1_mean_active_fraction": round(float((h1 > 0).mean()), 4),
            "h2_dead_fraction": round(float((h2.max(axis=0) == 0).mean()), 4),
            "h2_mean_active_fraction": round(float((h2 > 0).mean()), 4)},
        "pred_std": round(float(pred.std()), 1), "target_std": round(float(cp.std()), 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    r = evaluate(Path(args.model), args.name)
    print(json.dumps({"name": r["name"], "layout": r["layout"], "act": r["act"], "params": r["params"],
                      "val": {k: r["val"][k] for k in ("mae_cp", "pearson", "sign_accuracy")},
                      "tests": {k: (v["mae_cp"], v["pearson"]) for k, v in r["tests"].items()},
                      "phases": {k: v["mae_cp"] for k, v in r["val"]["phases"].items()},
                      "h2_dead": r["hidden_utilisation"]["h2_dead_fraction"],
                      "cal_slope": r["calibration"]["slope"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
