"""Evaluate exported Phase 13/14 NNUE models on frozen cp/WDL evaluation sets.

Reads the binary model header (NZ13HKP1 or NZ14NNU1) and computes exact numpy
forward passes matching the C++ engine. Reports MAE/RMSE/Pearson/sign accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experimental.phase14.tools.train14 import (HYBRID_SIZE, HYB2_SIZE, extract_features,
                                                pred_metrics, sha256_file)

ROOT = Path(__file__).resolve().parents[3]


def load_npz_model(path: Path):
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic in (b"NZ13HKP1", b"NZ14NNU1"):
            hdr = np.fromfile(f, dtype="<i4", count=4)
            ver, in_size, h, h2 = [int(x) for x in hdr]
            scale = float(np.fromfile(f, dtype="<f4", count=1)[0])
            emb = np.fromfile(f, dtype="<f4", count=in_size * h).reshape(in_size, h)
            b0 = np.fromfile(f, dtype="<f4", count=h)
            w1 = np.fromfile(f, dtype="<f4", count=h2 * h).reshape(h2, h)
            b1 = np.fromfile(f, dtype="<f4", count=h2)
            w2 = np.fromfile(f, dtype="<f4", count=h2)
            b2 = float(np.fromfile(f, dtype="<f4", count=1)[0])
        else:
            raise ValueError(f"bad model magic {magic!r}")
    return {"in_size": in_size, "h": h, "h2": h2, "scale": scale, "emb": emb, "b0": b0,
            "w1": w1, "b1": b1, "w2": w2, "b2": b2}


def arch_for_in(in_size: int) -> str:
    if in_size == HYBRID_SIZE:
        return "hybrid"
    if in_size == HYB2_SIZE:
        return "hyb2"
    raise ValueError(f"unsupported in_size {in_size}")


def predict_numpy(m, x, batch=4096):
    in_size, h, scale = m["in_size"], m["h"], m["scale"]
    pad = in_size
    emb = np.vstack([m["emb"], np.zeros((1, h), dtype=np.float32)])
    outs = []
    for s in range(0, len(x), batch):
        xb = x[s:s + batch].astype(np.int64)
        acc = emb[xb].sum(axis=1) + m["b0"][None, :]
        h1 = np.maximum(acc, 0.0)
        h2 = np.maximum(h1 @ m["w1"].T + m["b1"][None, :], 0.0)
        out = (h2 @ m["w2"] + m["b2"]) * scale
        outs.append(out.astype(np.float32))
    return np.concatenate(outs)


def eval_model(model_path: Path, sets: list[Path], clip: int = 2000):
    m = load_npz_model(model_path)
    arch = arch_for_in(m["in_size"])
    res = {"model": str(model_path), "model_sha256": sha256_file(model_path), "arch": arch,
           "in_size": m["in_size"], "hidden": m["h"], "hidden2": m["h2"], "sets": {}}
    for sp in sets:
        d = np.load(sp, allow_pickle=True)
        fens = d["fens"]
        cp = np.clip(d["cp"].astype(np.float32), -clip, clip)
        phase = d["phase"] if "phase" in d.files else None
        tag = hashlib.sha256((str(sp) + arch + str(len(fens))).encode()).hexdigest()[:12]
        cache = ROOT / f"artifacts/phase14/features/{arch}_eval_{sp.stem}_n{len(fens)}.npy"
        cache.parent.mkdir(parents=True, exist_ok=True)
        meta = cache.with_suffix(".json")
        if cache.exists() and meta.exists() and json.loads(meta.read_text()).get("model_arch") == arch:
            x = np.load(cache)
        else:
            x = extract_features(fens, arch)
            np.save(cache, x)
            meta.write_text(json.dumps({"model_arch": arch}))
        pred = predict_numpy(m, x)
        res["sets"][sp.name] = pred_metrics(pred, cp, phase)
        res["sets"][sp.name]["path"] = str(sp)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--clip", type=int, default=2000)
    args = ap.parse_args(argv)
    res = eval_model(Path(args.model), [Path(s) for s in args.sets], args.clip)
    txt = json.dumps(res, indent=1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt)
    print(json.dumps({k: v["mae_cp"] for k, v in res["sets"].items()}))
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
