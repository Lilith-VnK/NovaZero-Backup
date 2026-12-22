import numpy as np
import pytest

from novazero import board as B
from novazero import native as N
from novazero.encoding import legal_policy_map
from novazero.model_eval import ModelEvaluator

MODEL = "artifacts/smoke/model_export.npz"


@pytest.fixture(scope="module")
def native_model():
    N.load_model(MODEL)
    return MODEL


@pytest.mark.parametrize("name", list(B.PERFT_SUITE.keys()))
def test_native_perft_matches_python_and_expected(name):
    fen, counts = B.PERFT_SUITE[name]
    for depth, expected in enumerate(counts, 1):
        assert N.perft(fen, depth) == expected == B.perft(B.Board(fen), depth)


@pytest.mark.parametrize("fen", [
    B.START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "1n2k3/8/8/8/8/8/p7/4K1n1 b - - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
])
def test_native_legal_moves_match_python(fen):
    assert set(N.legal_moves(fen)) == set(B.Board(fen).legal_moves())


def test_native_incremental_accumulator_matches_refresh(native_model):
    fens = [B.START_FEN, B.PERFT_SUITE["kiwipete"][0], B.PERFT_SUITE["pos4"][0]]
    for fen in fens:
        assert N.acc_selftest(fen, plies=120, seed=11) < 1e-4


def test_native_eval_and_policy_match_python(native_model):
    ev = ModelEvaluator(MODEL)
    data = np.load("artifacts/data_smoke/test.npz", allow_pickle=True)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(data["fens"]), 16, replace=False)
    for i in idx:
        fen = str(data["fens"][i])
        bd = B.Board(fen)
        w_nat, cp_nat = N.eval_fen(fen)
        assert np.max(np.abs(w_nat - ev.wdl(bd))) < 1e-5
        assert abs(cp_nat - ev.cp(bd)) < 1e-2
        pis = sorted(legal_policy_map(bd).keys())
        lgt = ev._forward_board(bd)[1]
        nat = N.policy_logits(fen, pis)
        assert np.max(np.abs(np.array([lgt[p] for p in pis]) - nat)) < 1e-4


def test_native_search_mate_in_one_and_legal(native_model):
    r = N.search_fen("6k1/5ppp/8/8/8/8/8/R3K3 w Q - 0 1", max_depth=4)
    assert B.move_uci(r["best_move"]) == "a1a8"
    assert r["score"] == 100000 - 1
    bd = B.Board()
    eng = N.NativeSearchEngine(depth=3)
    m = eng(bd)
    assert m in bd.legal_moves()
    assert eng.last_info["depth"] >= 1


def test_native_depth1_score_is_best_child_eval(native_model):
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"
    bd = B.Board(fen)
    r = N.search_fen(fen, max_depth=1)
    best = max(-N.eval_fen((lambda c: (c.make_move(m), c.fen())[1])(B.Board(fen)))[1]
               for m in bd.legal_moves())
    assert abs(r["score"] - best) <= 1


def test_native_acc_selftest_reports_loaded_model(native_model):
    assert N.acc_selftest(B.START_FEN, 10, 1) >= 0.0
