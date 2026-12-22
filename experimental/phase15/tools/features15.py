"""NovaZero Phase 15: feature extraction for the shared-perspective hybrid layouts.

Must match experimental/phase15/engine/nnue.hpp exactly:
  layout legacy (1728): persp-split base + king-region features (Phase 13/14 format)
  layout shared (864):  base (own/opp x piece 6) x 64 + king-region 8 x 12, weights shared
  layout shared_mirror (864): the same, horizontally mirrored when the perspective king
                              (after the colour flip) stands on files e-h.

Each row has 64 int32 slots (2 features per piece), padded with in_size.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FEAT_CACHE = ROOT / "artifacts/phase15/features"
MAX_PIECES = 32
WIDTH = 64

SHARED_IN = 12 * 64 + 8 * 12  # 864
LEGACY_IN = 2 * 12 * 64 + 2 * 8 * 12  # 1728

LAYOUT_IDS = {"legacy": 0, "shared": 1, "shared_mirror": 2}


def king_bucket(king_sq_post: int) -> int:
    f = king_sq_post & 7
    r = king_sq_post >> 3
    return (4 if r >= 4 else 0) + (f if f < 4 else 7 - f)


def _shared_row(board: chess.Board, mirror: bool, in_size: int) -> list[int]:
    persp = 0 if board.turn == chess.WHITE else 1
    ksq_real = board.king(chess.WHITE if persp == 0 else chess.BLACK)
    ksq = ksq_real if persp == 0 else (ksq_real ^ 56)
    flip = mirror and ((ksq & 7) >= 4)
    kb = king_bucket(ksq)
    feats = []
    for sq, pc in board.piece_map().items():
        pt = pc.piece_type - 1  # pawn=0 .. king=5, same order as the C++ engine
        own = 0 if (pc.color == chess.WHITE) == (persp == 0) else 1
        s = sq if persp == 0 else (sq ^ 56)
        if flip:
            s ^= 7
        feats.append((own * 6 + pt) * 64 + s)
        feats.append(768 + kb * 12 + (own * 6 + pt))
    while len(feats) < WIDTH:
        feats.append(in_size)
    return feats


def _legacy_row(board: chess.Board, in_size: int) -> list[int]:
    persp = 0 if board.turn == chess.WHITE else 1
    ksq_real = board.king(chess.WHITE if persp == 0 else chess.BLACK)
    feats = []
    for sq, pc in board.piece_map().items():
        pt = pc.piece_type - 1
        own = 0 if (pc.color == chess.WHITE) == (persp == 0) else 1
        s = sq if persp == 0 else (sq ^ 56)
        feats.append(persp * 768 + (own * 6 + pt) * 64 + s)
        feats.append(2 * 12 * 64 + persp * 96 + king_bucket(ksq_real if persp == 0 else (ksq_real ^ 56)) * 12 + (own * 6 + pt))
    while len(feats) < WIDTH:
        feats.append(in_size)
    return feats


def _decode_fen(f) -> str:
    if isinstance(f, bytes):
        return f.decode("utf-8")
    return str(f)


def _extract_shared_chunk(fens) -> tuple[np.ndarray, np.ndarray]:
    n = len(fens)
    a = np.full((n, WIDTH), SHARED_IN, dtype=np.int16)
    b = np.full((n, WIDTH), SHARED_IN, dtype=np.int16)
    for i, f in enumerate(fens):
        board = chess.Board(_decode_fen(f))
        a[i, :] = _shared_row(board, False, SHARED_IN)
        b[i, :] = _shared_row(board, True, SHARED_IN)
    return a, b


def extract_shared(fens, workers: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Returns (shared, shared_mirror) int32 arrays of shape (n, 64)."""
    fens = list(fens)
    n = len(fens)
    chunks = [(i, min(n, i + 20000)) for i in range(0, n, 20000)]
    args = [fens[s:e] for s, e in chunks]
    if workers > 1 and n > 40000:
        with mp.Pool(workers) as pool:
            parts = pool.map(_extract_shared_chunk, args)
    else:
        parts = [_extract_shared_chunk(a) for a in args]
    a = np.concatenate([p[0] for p in parts], axis=0).astype(np.int32)
    b = np.concatenate([p[1] for p in parts], axis=0).astype(np.int32)
    return a, b


def extract_legacy(fens) -> np.ndarray:
    n = len(fens)
    out = np.full((n, WIDTH), LEGACY_IN, dtype=np.int32)
    for i, f in enumerate(fens):
        out[i, :] = _legacy_row(chess.Board(_decode_fen(f)), LEGACY_IN)
    return out


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_shared_features(fens, tag: str, source_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Loads (shared, mirror) arrays with a metadata cache keyed on the source hash."""
    FEAT_CACHE.mkdir(parents=True, exist_ok=True)
    n = len(fens)
    sha = _sha256_file(source_path)
    p1 = FEAT_CACHE / f"shared_{tag}_n{n}.npy"
    p2 = FEAT_CACHE / f"shared_mirror_{tag}_n{n}.npy"
    meta = FEAT_CACHE / f"shared_{tag}_n{n}.json"
    if p1.exists() and p2.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if m.get("source_sha256") == sha and m.get("rows") == n:
            return np.load(p1, mmap_mode="r"), np.load(p2, mmap_mode="r")
    a, b = extract_shared(fens)
    np.save(p1, a)
    np.save(p2, b)
    meta.write_text(json.dumps({"layout": "shared", "rows": n, "source_sha256": sha, "width": WIDTH,
                                "in_size": SHARED_IN}))
    return a, b


def load_legacy_features(fens, tag: str, source_path: Path) -> np.ndarray:
    """Reuses the Phase 14 hybrid feature cache when present, else extracts into Phase 15 cache."""
    p14 = ROOT / f"artifacts/phase14/features/hybrid_{tag}_n{len(fens)}.npy"
    if p14.exists():
        return np.load(p14, mmap_mode="r")
    FEAT_CACHE.mkdir(parents=True, exist_ok=True)
    n = len(fens)
    sha = _sha256_file(source_path)
    cache = FEAT_CACHE / f"legacy_{tag}_n{n}.npy"
    meta = FEAT_CACHE / f"legacy_{tag}_n{n}.json"
    if cache.exists() and meta.exists() and json.loads(meta.read_text()).get("source_sha256") == sha:
        return np.load(cache, mmap_mode="r")
    x = extract_legacy(fens)
    np.save(cache, x)
    meta.write_text(json.dumps({"layout": "legacy", "rows": n, "source_sha256": sha, "width": WIDTH,
                                "in_size": LEGACY_IN}))
    return x
