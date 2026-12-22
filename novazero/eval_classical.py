"""Classical handcrafted baseline evaluation: material + piece-square tables + bishop pair + mobility."""

from __future__ import annotations

from . import board as B

MATERIAL = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}

# Piece-square tables from white's perspective (a1 = index 0). Small, standard shape.
_PAWN = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, -20, -20, 10, 10, 5,
    5, -5, -10, 0, 0, -10, -5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, 5, 10, 25, 25, 10, 5, 5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
    0, 0, 0, 0, 0, 0, 0, 0,
]
_KNIGHT = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
_BISHOP = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
_ROOK = [
    0, 0, 0, 5, 5, 0, 0, 0,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    5, 10, 10, 10, 10, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
_QUEEN = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]
_KING = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]
PST = {1: _PAWN, 2: _KNIGHT, 3: _BISHOP, 4: _ROOK, 5: _QUEEN, 6: _KING}


def evaluate(bd: B.Board) -> int:
    """Static evaluation in centipawns from the side-to-move perspective."""
    score = 0
    board = bd.board
    bishops = {B.WHITE: 0, B.BLACK: 0}
    for sq in range(64):
        p = board[sq]
        if p == 0:
            continue
        pt = abs(p)
        color = 1 if p > 0 else -1
        if pt == 3:
            bishops[color] += 1
        table_sq = sq if color == B.WHITE else (sq ^ 56)
        val = MATERIAL[pt] + PST[pt][table_sq]
        if pt == 1:
            # passed-pawn bonus
            rank = sq >> 3
            adv = rank if color == B.WHITE else 7 - rank
            if adv >= 4:
                val += 10 * (adv - 3)
        score += color * val
    score += 25 * (bishops[B.WHITE] >= 2) - 25 * (bishops[B.BLACK] >= 2)
    # mobility for knights and bishops (cheap)
    for sq in range(64):
        p = board[sq]
        if p and abs(p) in (2, 3):
            color = 1 if p > 0 else -1
            n = sum(1 for t in B.KNIGHT_ATT[sq] if board[t] == 0 or (board[t] > 0) != (color > 0)) if abs(p) == 2 else 0
            score += color * n * 3
    # side-to-move relative, small tempo
    return score if bd.turn == B.WHITE else -score
