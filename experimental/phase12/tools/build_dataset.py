"""Phase 12 Stage 5 data pipeline: Stockfish-distilled value dataset with provenance.

Labels existing verified GM positions (union_v3 train/val + frozen test sets) with
Stockfish 19 evaluations. Stockfish is used strictly as a teacher oracle; no Maia
data is used. Writes:
  artifacts/phase12/datasets/nnue_sf10/{train,val,test_v4,test_b3,test_b4}.npz
  artifacts/phase12/datasets/nnue_sf10/manifest.json
  artifacts/phase12/datasets/nnue_sf10/data_audit.json
Run: python3 -m experimental.phase12.tools.build_dataset --workers 14 --depth 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import time

import chess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT_DIR = os.path.join(ROOT, "artifacts/phase12/datasets/nnue_sf10")
SF_BIN = os.path.join(ROOT, "tools/stockfish/stockfish/stockfish-linux-x86-64-universal")

SOURCES = [
    ("train", "artifacts/phase6/union_v3/train.npz"),
    ("val", "artifacts/phase6/union_v3/val.npz"),
    ("test_v4", "artifacts/phase5/data_gm_v4/test.npz"),
    ("test_b3", "artifacts/phase6/gm_broadcast_v3/test.npz"),
    ("test_b4", "artifacts/phase7/gm_broadcast_v4/test.npz"),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phase_bucket(fen: str) -> int:
    """0=opening, 1=middlegame, 2=endgame from material/phase heuristics."""
    board = chess.Board(fen)
    non_pawn = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        non_pawn += len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK))
    if non_pawn <= 6:
        return 2
    if board.fullmove_number <= 12:
        return 0
    return 1 if non_pawn > 6 else 2


def label_chunk(args):
    fens, depth, hash_mb = args
    proc = subprocess.Popen([SF_BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1)
    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()
    def until(tok):
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("stockfish exited")
            if line.startswith(tok):
                return line
    send("uci"); until("uciok")
    send(f"setoption name Hash value {hash_mb}")
    send("setoption name Threads value 1")
    send("isready"); until("readyok")
    out = []
    for fen in fens:
        send("position fen " + str(fen))
        send(f"go depth {depth}")
        cp = 0
        last_score = None
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("stockfish exited mid-search")
            if line.startswith("info") and " score " in line and " pv " in line:
                last_score = line.split(" score ")[1].split(" pv ")[0]
            if line.startswith("bestmove"):
                break
        if last_score is None:
            cp = 0
        elif last_score.startswith("mate"):
            n = int(last_score.split()[1])
            cp = 15000 if n > 0 else -15000
        else:
            cp = int(last_score.split()[1])
        out.append(max(-1500, min(1500, cp)))
    send("quit")
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--hash-mb", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    manifest = {
        "revision": "nz12-nnue-sf10-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher": {"engine": "Stockfish 19", "binary": rel_sf(), "sha256": sha256_file(SF_BIN),
                    "depth": args.depth, "threads": 1, "hash_mb": args.hash_mb,
                    "score_perspective": "side-to-move", "clip_cp": 1500,
                    "license_note": "Stockfish is GPLv3; used only as an evaluation oracle to label positions. No Stockfish code is included."},
        "sources": [],
        "splits": {},
    }
    for split, path in SOURCES:
        src = os.path.join(ROOT, path)
        d = np.load(src, allow_pickle=True)
        fens = np.array([str(x) for x in d["fens"]], dtype="<U80")
        n = len(fens)
        chunks = [(list(fens[i:i + args.chunk]), args.depth, args.hash_mb) for i in range(0, n, args.chunk)]
        with mp.Pool(args.workers) as pool:
            res = pool.map(label_chunk, chunks)
        cp = np.concatenate([np.array(r, dtype=np.int16) for r in res])
        assert len(cp) == n
        phases = np.array([phase_bucket(f) for f in fens], dtype=np.uint8)
        out = os.path.join(OUT_DIR, f"{split}.npz")
        np.savez_compressed(out, fens=fens, cp=cp, phase=phases)
        entry = {"split": split, "source": path, "source_sha256": sha256_file(src), "rows": int(n),
                 "output": os.path.relpath(out, ROOT), "output_sha256": sha256_file(out),
                 "cp_mean": round(float(cp.mean()), 2), "cp_std": round(float(cp.std()), 2),
                 "cp_abs_mean": round(float(np.abs(cp.astype(np.float32)).mean()), 2),
                 "phase_counts": {str(i): int((phases == i).sum()) for i in range(3)}}
        manifest["splits"][split] = entry
        print(split, entry["rows"], "rows", f"{time.time() - t0:.1f}s", flush=True)

    # Data audit: provenance, leakage between splits, sanity checks.
    train_fens = set(np.load(os.path.join(OUT_DIR, "train.npz"), allow_pickle=True)["fens"].tolist())
    audit = {"checks": {}, "leakage": {}}
    for split in manifest["splits"]:
        d = np.load(os.path.join(OUT_DIR, f"{split}.npz"), allow_pickle=True)
        cp = d["cp"].astype(np.int32)
        audit["checks"][split] = {
            "rows": int(len(cp)), "cp_min": int(cp.min()), "cp_max": int(cp.max()),
            "cp_zero_fraction": round(float((cp == 0).mean()), 4),
            "unique_fens": int(len(set(d["fens"].tolist()))),
            "strictly_clipped_to_1500": bool((np.abs(cp) <= 1500).all()),
        }
        if split != "train":
            inter = len(train_fens.intersection(set(d["fens"].tolist())))
            audit["leakage"][f"train∩{split}"] = inter
    manifest["data_audit"] = audit
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    with open(os.path.join(OUT_DIR, "data_audit.json"), "w") as fh:
        json.dump(audit, fh, indent=1)
    print("DONE", f"{time.time() - t0:.1f}s", json.dumps(audit["leakage"]))


def rel_sf() -> str:
    return os.path.relpath(SF_BIN, ROOT)


if __name__ == "__main__":
    main()
