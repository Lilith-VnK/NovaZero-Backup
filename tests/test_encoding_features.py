import chess

from novazero import board as B
from novazero.encoding import MOVE_STRS, MOVE_TO_IDX, legal_policy_map, move_to_policy_index
from novazero.features import NUM_FEATURES, extract_features


def test_policy_table_shape():
    assert len(MOVE_STRS) == 1858
    assert len(MOVE_TO_IDX) == 1858
    assert MOVE_STRS[0] == "a1b1"
    assert MOVE_STRS[-1] == "h7h8b"
    assert "e1h1" in MOVE_TO_IDX and "e1g1" in MOVE_TO_IDX


def test_every_legal_move_maps_uniquely_on_sample_positions():
    fens = [
        B.START_FEN,
        B.PERFT_SUITE["kiwipete"][0],
        B.PERFT_SUITE["pos4"][0],
        "8/2P5/8/8/8/8/8/K6k w - - 0 1",       # white promotion
        "7k/8/8/8/8/8/p7/K7 b - - 0 1",          # black promotion
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",  # both-side castling
    ]
    for fen in fens:
        bd = B.Board(fen)
        pm = legal_policy_map(bd)
        assert len(pm) == len(bd.legal_moves())
        assert all(0 <= i < 1858 for i in pm)


def test_castling_and_knight_promotion_encoding():
    bd = B.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    idxs = set(legal_policy_map(bd).keys())
    assert MOVE_TO_IDX["e1h1"] in idxs and MOVE_TO_IDX["e1a1"] in idxs
    bd2 = B.Board("8/2P5/8/8/8/8/8/K6k w - - 0 1")
    m = [x for x in bd2.legal_moves() if B.move_uci(x) == "c7c8n"]
    assert len(m) == 1
    assert MOVE_STRS[move_to_policy_index(bd2, m[0])] == "c7c8"
    m2 = [x for x in bd2.legal_moves() if B.move_uci(x) == "c7c8q"]
    assert MOVE_STRS[move_to_policy_index(bd2, m2[0])] == "c7c8q"


def test_black_move_index_is_canonical():
    bd = B.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    m = [x for x in bd.legal_moves() if B.move_uci(x) == "e7e5"]
    assert MOVE_STRS[move_to_policy_index(bd, m[0])] == "e2e4"


def test_features_case_symmetry():
    # a white-to-move position and its colour-mirrored black-to-move counterpart
    fen_w = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"
    flipped = "rnbqk2r/pppp1ppp/5n2/2b1p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 0 4"
    assert extract_features(B.Board(fen_w)) == extract_features(B.Board(flipped))


def test_fen_prefix_consistent_with_board_state():
    bd = B.Board(B.START_FEN)
    feats = extract_features(bd)
    assert all(0 <= f < NUM_FEATURES for f in feats)
    assert len(feats) == 30  # 32 pieces minus the two kings
