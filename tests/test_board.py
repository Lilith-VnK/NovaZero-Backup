import random

import chess
import pytest

from novazero import board as B


@pytest.mark.parametrize("name", list(B.PERFT_SUITE))
def test_perft_suite(name):
    fen, counts = B.PERFT_SUITE[name]
    bd = B.Board(fen)
    for depth, expected in enumerate(counts, 1):
        assert B.perft(bd, depth) == expected, f"{name} depth {depth}"


def test_fen_roundtrip():
    for fen, _ in B.PERFT_SUITE.values():
        assert B.Board(fen).fen() == fen


def test_random_walk_matches_python_chess():
    rng = random.Random(7)
    for fen in [B.START_FEN, B.PERFT_SUITE["kiwipete"][0], B.PERFT_SUITE["pos3"][0]]:
        bd = B.Board(fen)
        cb = chess.Board(fen)
        for ply in range(50):
            ours = {B.move_uci(m) for m in bd.legal_moves()}
            theirs = {m.uci() for m in cb.legal_moves}
            assert ours == theirs, f"{fen} ply {ply}: {ours ^ theirs}"
            if not ours:
                break
            u = rng.choice(sorted(ours))
            bd.make_uci(u)
            cb.push_uci(u)
            assert bd.fen() == cb.fen()


def test_make_unmake_restores_state():
    bd = B.Board(B.PERFT_SUITE["kiwipete"][0])
    before = bd.fen()
    h0 = bd.zobrist()
    legal = bd.legal_moves()
    for m in legal:
        undo = bd.make_move(m)
        bd.unmake_move(m, undo)
        assert bd.fen() == before
        assert bd.zobrist() == h0
