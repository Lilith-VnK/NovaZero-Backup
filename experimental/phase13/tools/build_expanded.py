"""Phase 13: expanded Stockfish-distilled training pool from all clean train-pool FENs.

Keeps Phase 12's labelled train split (union_v3 train) and adds every unique FEN from
other repository train pools that is absent from all frozen eval/val/test sets.
Stockfish is used only as a labelling oracle.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

import chess
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from experimental.phase12.tools.build_dataset import label_chunk, phase_bucket, sha256_file, SF_BIN  # noqa: E402

OUT = os.path.join(REPO, "artifacts/phase13/datasets/expanded_sf10")
EVAL_FILES = [
    "artifacts/phase12/datasets/nnue_sf10/val.npz",
    "artifacts/phase12/datasets/nnue_sf10/test_v4.npz",
    "artifacts/phase12/datasets/nnue_sf10/test_b3.npz",
    "artifacts/phase12/datasets/nnue_sf10/test_b4.npz",
    "artifacts/phase6/union_v3/val.npz",
    "artifacts/phase6/gm_broadcast_v3/val.npz",
    "artifacts/phase7/gm_broadcast_v4/val.npz",
    "artifacts/phase5/data_gm_v4/val.npz",
    "artifacts/phase5/data_gm_v4/test.npz",
    "artifacts/phase6/gm_broadcast_v3/test.npz",
    "artifacts/phase7/gm_broadcast_v4/test.npz",
]
EXTRA_TRAIN_POOLS = [
    "artifacts/phase7/gm_broadcast_v4/train.npz",
    "artifacts/phase6/gm_broadcast_v1/train.npz",
    "artifacts/phase6/gm_broadcast_v2/train.npz",
    "artifacts/phase6/gm_broadcast_v3/train.npz",
    "artifacts/phase5/data_gm_v1/train.npz",
    "artifacts/phase3/human_dataset.npz",
]


def label_safe(args):
    fens, depth, hash_mb = args
    try:
        cps = label_chunk((fens, depth, hash_mb))
        return list(fens), [[f, int(c)] for f, c in zip(fens, cps)]
    except Exception:
        pairs = []
        for fen in fens:
            try:
                cps = label_chunk(([fen], depth, hash_mb))
                pairs.append([fen, int(cps[0])])
            except Exception:
                continue
        return [p[0] for p in pairs], pairs


def decode_fen(x) -> str:
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    s = str(x)
    if len(s) >= 3 and s[0] == "b" and s[1] in "'\"" and s[-1] == s[1]:
        return s[2:-1]
    return s


def fens_of(path: str) -> set[str]:
    z = np.load(os.path.join(REPO, path), allow_pickle=True)
    k = "fens" if "fens" in z.files else "fen"
    return set(decode_fen(x) for x in z[k])


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    base = np.load(os.path.join(REPO, "artifacts/phase12/datasets/nnue_sf10/train.npz"), allow_pickle=True)
    raw_base_fens = [decode_fen(x) for x in base["fens"]]
    evals = set()
    for p in EVAL_FILES:
        evals |= fens_of(p)
    keep = [i for i, f in enumerate(raw_base_fens) if f not in evals]
    dropped_base = len(raw_base_fens) - len(keep)
    base_fens = [raw_base_fens[i] for i in keep]
    base_cp = base["cp"][keep].astype(np.int16)
    base_phase = base["phase"][keep].astype(np.uint8)
    seen = set(base_fens)
    new_fens, provenance = [], {}
    for p in EXTRA_TRAIN_POOLS:
        pool = fens_of(p)
        add = sorted((pool - evals) - seen)
        provenance[p] = {"pool_unique": len(pool), "added_new": len(add)}
        new_fens.extend(add)
        seen |= set(add)
    print("new fens", len(new_fens), "evals excluded", len(evals), f"{time.time()-t0:.1f}s", flush=True)
    new_fens.sort()
    valid = []
    for f in new_fens:
        try:
            b = chess.Board(f)
            if b.is_valid():
                valid.append(f)
        except Exception:
            continue
    invalid = len(new_fens) - len(valid)
    chunks = [(valid[i:i + 500], 10, 32) for i in range(0, len(valid), 500)]
    with mp.Pool(14) as pool:
        res = pool.map(label_safe, chunks)
    labeled = [pair for _, pairs in res for pair in pairs]
    new_fens = [p[0] for p in labeled]
    new_cp = np.array([p[1] for p in labeled], dtype=np.int16)
    new_ph = np.array([phase_bucket(f) for f in new_fens], dtype=np.uint8)
    fens = np.array(base_fens + new_fens, dtype="<U80")
    cp = np.concatenate([base_cp, new_cp])
    phase = np.concatenate([base_phase, new_ph])
    out = os.path.join(OUT, "train.npz")
    np.savez_compressed(out, fens=fens, cp=cp, phase=phase)
    leak = {p: len(set(fens.tolist()) & fens_of(p)) for p in EVAL_FILES}
    manifest = {
        "revision": "nz13-expanded-sf10-v2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher": {"engine": "Stockfish 19", "sha256": sha256_file(SF_BIN), "depth": 10, "threads": 1,
                    "clip_cp": 1500, "score_perspective": "side-to-move"},
        "base": {"source": "artifacts/phase12/datasets/nnue_sf10/train.npz", "rows_before_eval_filter": len(raw_base_fens),
                 "rows": len(base_fens), "dropped_eval_overlap": dropped_base,
                 "sha256": sha256_file(os.path.join(REPO, "artifacts/phase12/datasets/nnue_sf10/train.npz"))},
        "added_pools": provenance,
        "rows": int(len(fens)), "unique_fens": int(len(set(fens.tolist()))),
        "invalid_fen_skipped": invalid, "sf_error_skipped": int(len(valid) - len(new_fens)),
        "leakage_vs_eval_sets": leak,
        "output": "artifacts/phase13/datasets/expanded_sf10/train.npz", "output_sha256": sha256_file(out),
        "cp_mean": round(float(cp.mean()), 2), "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print("DONE", len(fens), "rows", f"{time.time()-t0:.1f}s", "leak", leak, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
