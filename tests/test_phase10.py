import numpy as np
import pytest

from novazero import native as N
from novazero.board import Board
from novazero.features import extract_features_v2
from novazero.model_eval import ModelEvaluator, _softmax
from novazero.phase10_calibration import scale_export
from novazero.phase_signal import material_points_from_fen


GATE = "artifacts/phase9/models/gate/model_export.npz"
SHARED = "artifacts/phase9/models/shared/model_export.npz"
FEN = "r1bqk2r/ppppbppp/2n2n2/4p1B1/2B1P3/3P1N2/PPP2PPP/RN1QK2R w KQkq - 3 6"


def test_forward_features_raw_softmax_matches_probabilities():
    bd = Board(FEN)
    feats = extract_features_v2(bd)
    mat = material_points_from_fen(bd.fen())
    for path in (SHARED, GATE):
        ev = ModelEvaluator(path)
        wdl, _ = ev.forward_features(feats, material=mat)
        raw, _ = ev.forward_features_raw(feats, material=mat)
        assert np.allclose(_softmax(raw), wdl, atol=1e-6)


def test_raw_logits_scale_by_temperature():
    for path in (SHARED, GATE):
        ev = ModelEvaluator(path)
        raw, _ = ev.forward_features_raw([], material=40)
        assert not np.allclose(_softmax(raw), _softmax(raw / 2.5))


def test_scale_export_divides_all_wdl_heads_only():
    data = np.load(GATE)
    scaled = scale_export(data, 2.0)
    assert scaled.keys() == set(data.files)
    for k in data.files:
        if k.startswith("w_wdl") or k.startswith("b_wdl"):
            assert np.allclose(scaled[k], data[k] / 2.0)
        else:
            assert np.allclose(scaled[k], data[k])


def test_calibrated_artifact_matches_native_and_numpy():
    src = "artifacts/phase10/models_calibrated/p9_gate_draw05/model_export.npz"
    ev_cal = ModelEvaluator(src)
    wdl_cal = ev_cal.wdl(Board(FEN))
    info = N.load_model(src)
    assert info["wdl_experts"] == 2 and info["gated"] is True
    out, _ = N.eval_fen(FEN)
    assert np.max(np.abs(np.asarray(out) - wdl_cal)) < 1e-5


def test_phase10_data_audit_detects_consecutive_and_repeat_rows():
    from novazero.phase10_data_audit import per_game_stats, placement_stats

    game_hash = np.array([10, 10, 10, 20, 20], dtype=np.uint64)
    ply = np.array([0, 1, 3, 0, 1], dtype=np.uint16)
    stats = per_game_stats(game_hash, ply)
    assert stats["games"] == 2
    assert stats["rows_per_game"]["max"] == 3
    assert stats["consecutive_ply_row_frac"] == pytest.approx(2 / 5)

    fens = np.array(["8/8 w - - 0 1", "8/8 b - - 0 1", "8/8 w - - 0 1",
                     "8/8 w - - 0 1", "8/8 b - - 0 1"], dtype=object)
    pstats = placement_stats(fens, game_hash)
    assert pstats["unique_placements_global"] == 1
    assert pstats["repeat_placement_within_game_frac"] == pytest.approx(3 / 5)


def _cell(elo, half):
    return {"elo": elo, "elo_ci95_halfwidth": half}


def test_promotion_decision_requires_positive_ci_at_all_budgets():
    from novazero.phase10_summary import decide_promotion

    ok = {"all_match": True}
    screen = {"T050": _cell(88.7, 38.6), "T075": _cell(88.7, 49.0)}
    confirm = {
        "T050": {"nodes12000": _cell(60.0, 30.0), "movetime100": _cell(50.0, 35.0)},
        "T075": {"nodes12000": _cell(10.0, 45.0), "movetime100": _cell(80.0, 30.0)},
    }
    d = decide_promotion(confirm, screen, ok)
    assert d["decision"] == "promote"
    assert d["promoted_candidates"] == ["T050"]

    # CI includes zero at 100 ms -> not confirmed even if mean is positive.
    confirm["T050"]["movetime100"] = _cell(40.0, 55.0)
    d = decide_promotion(confirm, screen, ok)
    assert d["decision"] == "no_promotion"
    assert "T050:movetime100" in d["failing_checks"]

    # Failed preservation blocks promotion.
    confirm["T050"]["movetime100"] = _cell(50.0, 35.0)
    d = decide_promotion(confirm, screen, {"all_match": False})
    assert d["decision"] == "no_promotion"

    # Missing confirmation cell cannot promote.
    confirm["T050"]["nodes12000"] = None
    d = decide_promotion(confirm, screen, ok)
    assert d["decision"] == "no_promotion"
