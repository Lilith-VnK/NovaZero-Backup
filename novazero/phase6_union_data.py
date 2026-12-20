"""Build a leakage-cleaned union of Phase 5 v4 train/val and GM-vs-GM v3 train/val.

All clusters (piece placement + side to move) overlapping any validation or test split are
removed from the training rows, and exact FEN duplicates between training sources are
deduplicated (Phase 5 v4 rows win). Original datasets are never modified.

Usage: python3 -m novazero.phase6_union_data --config configs/phase6_union_v3.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

COMMON_KEYS = ("features", "feat_len", "wdl", "pol_idx", "pol_prob", "pol_len", "fens",
               "side", "ply", "game_hash")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clusters(fens: np.ndarray) -> set[str]:
    return {" ".join(str(f).split()[:2]) for f in fens.tolist()}


def _load(src: Path, split: str) -> dict:
    z = np.load(src / f"{split}.npz")
    return {k: z[k] for k in COMMON_KEYS}


def _concat(parts: list[tuple[int, dict]]) -> dict:
    out = {}
    for k in COMMON_KEYS:
        arrs = [p[k] for _, p in parts]
        dtype = np.dtype(str(max((a.dtype for a in arrs), key=lambda d: d.itemsize)))
        if k == "fens":
            dtype = np.dtype("U80")
        out[k] = np.concatenate([a.astype(dtype) for a in arrs], axis=0)
    out["domain_id"] = np.concatenate([
        np.full(len(p["wdl"]), did, dtype=np.uint8) for did, p in parts
    ])
    return out


def build(config: dict) -> dict:
    t0 = time.time()
    v4_dir, gm_dir = Path(config["v4_dir"]), Path(config["gm_dir"])
    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    v4 = {s: _load(v4_dir, s) for s in ("train", "val", "test")}
    gm = {s: _load(gm_dir, s) for s in ("train", "val", "test")}
    clusters = {
        "v4": {s: _clusters(v4[s]["fens"]) for s in ("train", "val", "test")},
        "gm": {s: _clusters(gm[s]["fens"]) for s in ("train", "val", "test")},
    }
    fens = {
        "v4": {s: set(v4[s]["fens"].tolist()) for s in ("train", "val", "test")},
        "gm": {s: set(gm[s]["fens"].tolist()) for s in ("train", "val", "test")},
    }

    blocked_v4 = clusters["v4"]["val"] | clusters["v4"]["test"] | clusters["gm"]["val"] | clusters["gm"]["test"]
    blocked_gm = clusters["gm"]["val"] | clusters["gm"]["test"] | clusters["v4"]["val"] | clusters["v4"]["test"]

    def mask_keep(arr: dict, blocked: set[str]) -> np.ndarray:
        return np.array([(" ".join(str(f).split()[:2]) not in blocked) for f in arr["fens"].tolist()])

    def take(arr: dict, keep: np.ndarray) -> dict:
        return {k: v[keep] for k, v in arr.items()}

    v4_keep = mask_keep(v4["train"], blocked_v4)
    gm_keep = mask_keep(gm["train"], blocked_gm)
    gm_train_clean = take(gm["train"], gm_keep)
    # exact-FEN duplicates between the two training sources: keep v4 row, drop gm row
    seen = set(v4["train"]["fens"][v4_keep].tolist())
    dedup_keep = np.array([f not in seen for f in gm_train_clean["fens"].tolist()])
    gm_train_clean = take(gm_train_clean, dedup_keep)
    v4_train_clean = take(v4["train"], v4_keep)

    union_train = _concat([(0, v4_train_clean), (1, gm_train_clean)])
    union_val = _concat([(0, v4["val"]), (1, gm["val"])])

    train_fens = set(union_train["fens"].tolist())
    train_clusters = _clusters(union_train["fens"])
    leak = {}
    for domain, splits in (("v4", v4), ("gm", gm)):
        for split in ("val", "test"):
            leak[f"{domain}_{split}_fen"] = len(train_fens & fens[domain][split])
            leak[f"{domain}_{split}_cluster"] = len(train_clusters & clusters[domain][split])

    for split, arr in (("train", union_train), ("val", union_val)):
        np.savez_compressed(out_dir / f"{split}.npz", **arr)

    manifest = {
        "revision": config.get("revision", "nova-union-v1"),
        "v4_dir": str(v4_dir),
        "gm_dir": str(gm_dir),
        "v4_manifest_sha256": _sha256(v4_dir / "manifest.json"),
        "gm_manifest_sha256": _sha256(gm_dir / "manifest.json"),
        "counts": {
            "v4_train_source": int(len(v4["train"]["wdl"])),
            "v4_train_dropped_blocked_cluster": int((~v4_keep).sum()),
            "v4_train_kept": int(len(v4_train_clean["wdl"])),
            "gm_train_source": int(len(gm["train"]["wdl"])),
            "gm_train_dropped_blocked_cluster": int((~gm_keep).sum()),
            "gm_train_dropped_duplicate_fen": int((~dedup_keep).sum()),
            "gm_train_kept": int(len(gm_train_clean["wdl"])),
            "union_train": int(len(union_train["wdl"])),
            "v4_val": int(len(v4["val"]["wdl"])),
            "gm_val": int(len(gm["val"]["wdl"])),
            "union_val": int(len(union_val["wdl"])),
            "domain_id_legend": {"0": "phase5_v4", "1": "gm_broadcast"},
        },
        "leakage_check_vs_eval": leak,
        "clean": all(v == 0 for v in leak.values()),
        "elapsed_sec": time.time() - t0,
        "outputs_sha256": {name: _sha256(out_dir / name) for name in ("train.npz", "val.npz")},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    manifest = build(cfg)
    print(json.dumps(manifest["counts"], indent=1))
    print("leakage", manifest["leakage_check_vs_eval"], "clean", manifest["clean"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
