"""Position-characteristic signals (game phase / material) for Phase 9 conditioning.

Phase identification uses meaningful position characteristics, not ply count alone:
the primary signal is total non-king material points (P=1, N/B=3, R=5, Q=9, both
sides combined). Distribution on union_v3 train (50k sample): min 12, p10 41,
p25 55, median 68, p75 76, max 78 (starting position = 78).

Buckets:
- 2-expert phase signal: endgame M <= 22, else rest (~0.9% endgame in union_v3 train;
  the gm_v3 broadcast data is draw-heavy and reaches endgames far more often).
- 4-bucket piece-count signal: [0,22], (22,44], (44,62], (62,78].

Everything here is computed from the FEN board part only, so it never leaks labels.
"""

from __future__ import annotations

import numpy as np

MATERIAL_VALUES = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9,
                   "p": 1, "n": 3, "b": 3, "r": 5, "q": 9}

ENDGAME_MATERIAL = 22          # endgame when total non-king material <= 22
PIECE_BUCKET_EDGES = (22, 44, 62)   # 4 buckets: <=22, 23..44, 45..62, 63..78
MAX_MATERIAL = 78              # 2 * (8*1 + 2*3 + 2*5 + 9)
MAX_EXPERTS = len(PIECE_BUCKET_EDGES) + (MAX_MATERIAL - PIECE_BUCKET_EDGES[-1])


def material_points(board_part: str) -> int:
    return sum(MATERIAL_VALUES.get(c, 0) for c in board_part if c.isalpha())


def material_points_from_fen(fen: str) -> int:
    return material_points(fen.split()[0])


def expert_cut_points(n_experts: int) -> tuple[int, ...]:
    """Upper material bound of each expert head except the last (inclusive).

    The first cuts follow the piece-count bucket edges, so 2 heads separate
    endgame (M <= 22) from the rest and 4 heads reproduce PIECE_BUCKET_EDGES.
    Higher counts split the remaining 16 material points (63..78) evenly into
    non-empty buckets, up to MAX_EXPERTS = 19. The integer formula matches
    native/nnue.hpp NNUEWeights::expert_cut_point.
    """
    n = int(n_experts)
    if n < 1 or n > MAX_EXPERTS:
        raise ValueError(f"n_experts must be in [1, {MAX_EXPERTS}], got {n_experts}")
    n_cuts = n - 1
    if n_cuts <= len(PIECE_BUCKET_EDGES):
        return PIECE_BUCKET_EDGES[:n_cuts]
    extra_cuts = n_cuts - len(PIECE_BUCKET_EDGES)
    buckets = extra_cuts + 1
    lo, hi = PIECE_BUCKET_EDGES[-1], MAX_MATERIAL
    return tuple(PIECE_BUCKET_EDGES) + tuple(
        lo + (k * (hi - lo)) // buckets for k in range(1, buckets))


def expert_id(material: int, n_experts: int) -> int:
    if n_experts <= 1:
        return 0
    for i, edge in enumerate(expert_cut_points(n_experts)):
        if material <= edge:
            return i
    return n_experts - 1


def expert_array(materials: np.ndarray, n_experts: int) -> np.ndarray:
    mats = np.asarray(materials, dtype=np.int64)
    if n_experts <= 1:
        return np.zeros(mats.shape, dtype=np.int64)
    cuts = np.asarray(expert_cut_points(n_experts), dtype=np.int64)
    return np.searchsorted(cuts, mats, side="left").astype(np.int64)


def phase2_id(board_part: str) -> int:
    """0 = endgame (M <= 22), 1 = rest."""
    return expert_id(material_points(board_part), 2)


def piece4_id(board_part: str) -> int:
    """Piece-count expert bucket: 0..3."""
    return expert_id(material_points(board_part), 4)


def material_array(fens: np.ndarray) -> np.ndarray:
    return np.array([material_points_from_fen(f) for f in fens], dtype=np.int16)


def phase2_array(fens: np.ndarray) -> np.ndarray:
    return expert_array(material_array(fens), 2)


def piece4_array(fens: np.ndarray) -> np.ndarray:
    return expert_array(material_array(fens), 4)
