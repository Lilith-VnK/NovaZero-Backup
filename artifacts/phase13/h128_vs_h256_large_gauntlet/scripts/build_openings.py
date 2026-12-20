"""Build the 500-opening bank for the H128 vs H256 large gauntlet.

First 100 lines are the frozen phase13_100 bank (used by the existing 96-game
baseline and the continuation to 200 games). Lines 100-499 are 400 new legal
opening lines generated with a fixed-seed, deterministic shallow-search
(2-ply alpha-beta, material + piece-square evaluation, small root noise)
sampler. No external data, engine or network dependency. Output is validated
with match_v2.validate_openings.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import chess

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from benchmarks.maia.openings import OPENING_BANK
from experimental.phase13.tools.openings_bank import EXTRA_50
from experimental.phase13.tools.match_v2 import validate_openings

OUT = Path(__file__).resolve().parents[1] / "openings" / "openings_500.json"
META = Path(__file__).resolve().parents[1] / "openings" / "openings_500_meta.json"

VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500,
       chess.QUEEN: 900, chess.KING: 0}


def center(sq: int) -> float:
    f = chess.square_file(sq)
    r = chess.square_rank(sq)
    return 3.5 - max(abs(f - 3.5), abs(r - 3.5))


def eval_white(board: chess.Board) -> float:
    s = 0.0
    for sq, p in board.piece_map().items():
        v = VAL[p.piece_type]
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        rr = r if p.color else 7 - r
        if p.piece_type == chess.PAWN:
            v += 6 * rr + (14 if f in (3, 4) else 6 if f in (2, 5) else 0)
        elif p.piece_type == chess.KNIGHT:
            v += 10 * center(sq) - (28 if f in (0, 7) else 0)
        elif p.piece_type == chess.BISHOP:
            v += 6 * center(sq)
        elif p.piece_type == chess.ROOK:
            v += 2 * center(sq) + (14 if rr == 6 else 0)
        elif p.piece_type == chess.QUEEN:
            v += 3 * center(sq)
        elif p.piece_type == chess.KING:
            if (p.color and sq == chess.G1) or (not p.color and sq == chess.G8):
                v += 22
            if rr == 0 and f in (0, 7):
                v -= 12
        s += v if p.color else -v
    return s


def negamax(board: chess.Board, depth: int, alpha: float, beta: float) -> float:
    if depth == 0 or board.is_game_over():
        if board.is_checkmate():
            return -100000.0 + 10 * depth
        if board.is_game_over():
            return 0.0
        return eval_white(board) if board.turn else -eval_white(board)
    best = -1e9
    moves = sorted(board.legal_moves,
                   key=lambda m: (board.is_capture(m), board.gives_check(m)), reverse=True)
    for mv in moves:
        board.push(mv)
        v = -negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        if v > best:
            best = v
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


HOME_MINOR = {chess.KNIGHT: {"b1", "g1", "b8", "g8"}, chess.BISHOP: {"c1", "f1", "c8", "f8"}}


def opening_prior(board: chess.Board, mv: chess.Move, ply: int, moved: dict[int, int]) -> float:
    p = board.piece_at(mv.from_square)
    cap = board.piece_type_at(mv.to_square)
    f = chess.square_file(mv.to_square)
    home_rank = 1 if board.turn == chess.WHITE else 6
    s = 0.0
    if p.piece_type == chess.PAWN:
        from_home = chess.square_rank(mv.from_square) == home_rank
        if cap is not None:
            s += 30.0
        elif from_home:
            if f in (3, 4):
                s += 50.0
            elif f in (2, 5):
                s += 32.0
            else:
                s -= 70.0
        elif f in (0, 7):
            s -= 50.0
    elif p.piece_type == chess.KNIGHT:
        from_sq = chess.square_name(mv.from_square)
        if from_sq in HOME_MINOR[chess.KNIGHT]:
            s += 32.0
            if f in (0, 7):
                s -= 55.0
        if moved.get(mv.from_square, 0) > 0 and cap is None:
            s -= 16.0
    elif p.piece_type == chess.BISHOP:
        from_sq = chess.square_name(mv.from_square)
        if from_sq in HOME_MINOR[chess.BISHOP]:
            s += 26.0
        if f in (0, 7):
            s -= 30.0
        if moved.get(mv.from_square, 0) > 0 and cap is None:
            s -= 16.0
    elif p.piece_type == chess.QUEEN:
        if board.fullmove_number <= 5 and cap is None:
            s -= 55.0
    elif p.piece_type == chess.ROOK:
        s -= 45.0
    elif p.piece_type == chess.KING:
        s += 45.0 if board.is_castling(mv) else -60.0
    return s


def sample_line(rng: random.Random, plies: int) -> list[str] | None:
    board = chess.Board()
    line: list[str] = []
    moved: dict[int, int] = {}
    for ply in range(plies):
        if board.is_game_over():
            return None
        scored = []
        for mv in board.legal_moves:
            prior = opening_prior(board, mv, ply, moved)
            board.push(mv)
            v = -negamax(board, 1, -1e9, 1e9) + prior + rng.gauss(0, 10.0)
            board.pop()
            scored.append((mv, v))
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:3]
        weights = [math.exp((v - top[0][1]) / 20.0) for _, v in top]
        mv = rng.choices([m for m, _ in top], weights=weights, k=1)[0]
        moved[mv.from_square] = moved.get(mv.from_square, 0) + 1
        line.append(mv.uci())
        board.push(mv)
    if board.is_check() or board.is_game_over():
        return None
    return line


def main() -> None:
    base = [list(o) for o in OPENING_BANK] + [list(o) for o in EXTRA_50]
    assert len(base) == 100
    seen = {tuple(o) for o in base}
    rng = random.Random(20261219)
    new: list[list[str]] = []
    attempts = 0
    while len(new) < 400:
        attempts += 1
        plies = 8 if len(new) % 2 == 0 else 10
        line = sample_line(rng, plies)
        if line is None:
            continue
        key = tuple(line)
        if key in seen:
            continue
        if any(key[:len(b)] == tuple(b) for b in base if len(b) <= len(key)):
            continue
        seen.add(key)
        new.append(line)
    bank = base + new
    validate_openings(bank)
    OUT.write_text(json.dumps(bank, indent=1) + "\n")
    META.write_text(json.dumps({
        "total": len(bank),
        "frozen_prefix": 100,
        "generated": 400,
        "generator": "seeded 2-ply alpha-beta (material+PST) top-3 weighted sampler, root noise sd 18cp, seed 20261219, 8/10 plies alternating",
        "attempts": attempts,
        "validated": "match_v2.validate_openings passed",
    }, indent=1) + "\n")
    print("wrote", OUT, "lines", len(bank), "attempts", attempts)
    for line in new[:16]:
        print(" ".join(line))


if __name__ == "__main__":
    main()
