"""Half-king sparse feature extraction for the NovaZero NNUE-style evaluator.

Canonical orientation: side to move = "own". If black is to move, squares are rank-mirrored
(sq ^ 56) and colours are swapped conceptually.
Feature index = own_king_sq_canonical * 640 + piece_slot * 64 + piece_sq_canonical
piece_slot in 0..4 = own P,N,B,R,Q (kings excluded), 6..10 = opponent P,N,B,R,Q.
"""

from __future__ import annotations

from . import board as B

NUM_FEATURES = 64 * 640  # 40960
PAD_FEATURE = NUM_FEATURES  # dummy embedding row for padded batches
NUM_FEATURES_PADDED = NUM_FEATURES + 1


def extract_features(bd: B.Board) -> list[int]:
    flip = 0 if bd.turn == B.WHITE else 56
    own = bd.turn
    ksq = bd.king_sq[own] ^ flip
    base = ksq * 640
    feats = []
    board = bd.board
    for sq in range(64):
        p = board[sq]
        if p == 0:
            continue
        pt = abs(p)
        if pt == B.KING:
            continue
        color = 1 if p > 0 else -1
        slot = (0 if color == own else 6) + (pt - 1)
        feats.append(base + slot * 64 + (sq ^ flip))
    feats.sort()
    return feats
