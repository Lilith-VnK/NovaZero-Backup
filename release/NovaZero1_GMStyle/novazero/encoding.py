"""Lc0-compatible 1858-move policy encoding, generated from its definition.

Ordering (verified in SOURCE_REGISTRY.md S02/S11 against the ChessFENS `policy_index.py`):
1. All (from, to) pairs in square order (a1..h8, a1..h8) where `to` is reachable from `from`
   by a queen-like ray or a knight move: 1792 entries.
2. For each 7th-rank -> 8th-rank pawn-like pair (file difference <= 1), in the same from/to order,
   the underpromotion suffix entries "q", "r", "b": 66 entries.
Moves are expressed in the canonical side-to-move orientation: black moves are rank-mirrored
(square ^ 56) so that the mover's pawns move "up". Castling is encoded as king-to-rook-square
(e1h1, e1a1, e8h8, e8a8) and knight promotion as the 4-character move (e.g. c7c8).
"""

from __future__ import annotations

from .board import BISHOP, KING, QUEEN, ROOK

PROMO_SUFFIX = {QUEEN: "q", ROOK: "r", BISHOP: "b"}  # knight keeps the 4-character form

FILES = "abcdefgh"
RANKS = "12345678"
NUM_POLICY = 1858


def _name(sq: int) -> str:
    return FILES[sq & 7] + RANKS[sq >> 3]


def _reachable(f: int, t: int) -> bool:
    if f == t:
        return False
    df = abs((f & 7) - (t & 7))
    dr = abs((f >> 3) - (t >> 3))
    return (df == 1 and dr == 2) or (df == 2 and dr == 1) or df == 0 or dr == 0 or df == dr


def _build_tables():
    strs = [_name(f) + _name(t) for f in range(64) for t in range(64) if _reachable(f, t)]
    for f in range(48, 56):
        for t in range(56, 64):
            if abs((f & 7) - (t & 7)) <= 1:
                for s in "qrb":
                    strs.append(_name(f) + _name(t) + s)
    assert len(strs) == NUM_POLICY
    to_idx = {s: i for i, s in enumerate(strs)}
    assert len(to_idx) == NUM_POLICY
    return strs, to_idx


MOVE_STRS, MOVE_TO_IDX = _build_tables()

CASTLE_ROOK = {4: 7, 60: 63, 2: 0, 58: 56}  # king destination square -> rook square


def move_to_policy_index(board, m: int) -> int:
    """Map a legal move on `board` (side to move = board.turn) to its 1858 index."""
    frm = m & 63
    to = (m >> 6) & 63
    prom = (m >> 12) & 7
    flip = 0 if board.turn == 1 else 56
    piece = abs(board.board[frm])
    if piece == KING and abs((to & 7) - (frm & 7)) == 2:
        # castling: king moves two files toward the rook it captures
        rook = frm + 3 if (to & 7) > (frm & 7) else frm - 4
        s = _name(frm ^ flip) + _name(rook ^ flip)
    else:
        s = _name(frm ^ flip) + _name(to ^ flip) + PROMO_SUFFIX.get(prom, "")
    return MOVE_TO_IDX[s]


def legal_policy_map(board) -> dict[int, int]:
    """Return {policy_index: move} for every legal move of `board`."""
    return {move_to_policy_index(board, m): m for m in board.legal_moves()}
