import numpy as np
import pytest

from novazero import native as N
from novazero.board import Board
from novazero.features import extract_features_v2
from novazero.model_eval import ModelEvaluator
from novazero.phase11_data import _select_cap
from novazero.phase11_diagnostics import ExportModel, _ece, _softmax, wdl_metrics
from novazero.phase11_gm_eval import policy_metrics
from novazero.phase11_summary import _margin_from_command, build_arms, promotion_decision
from novazero.phase_signal import material_points_from_fen

FEN = "r1bqk2r/ppppbppp/2n2n2/4p1B1/2B1P3/3P1N2/PPP2PPP/RN1QK2R w KQkq - 3 6"
SHARED = "artifacts/phase9/models/shared/model_export.npz"
GATE = "artifacts/phase9/models/gate_draw05/model_export.npz"
PHASE5 = "release/NovaZero2_GMStyle/weights/nnue_primary.npz"
PHASE11 = "artifacts/phase11/models/cap32_shared_draw05/model_export.npz"


def _padded_features(path, fen):
    feats = extract_features_v2(Board(fen))
    ev = ModelEvaluator(path)
    limit = ev.emb.shape[0] - 1
    out = np.full((1, 64), limit, dtype=np.int64)
    out[0, :len(feats)] = feats
    return out, feats


@pytest.mark.parametrize("path", [SHARED, GATE, PHASE5, PHASE11])
def test_export_model_batch_forward_matches_numpy_evaluator(path):
    batch, feats = _padded_features(path, FEN)
    mat = material_points_from_fen(FEN)
    model = ExportModel(path)
    logits, pol = model.forward(batch, np.array([FEN]))
    ev = ModelEvaluator(path)
    raw, ev_pol = ev.forward_features_raw(feats, material=mat if ev.wdl_experts > 1 else None)
    assert np.allclose(logits[0], raw, atol=1e-5)
    assert np.allclose(pol[0], ev_pol, atol=1e-5)


@pytest.mark.parametrize("path", [GATE, PHASE5, PHASE11])
def test_export_model_matches_native_wdl(path):
    batch, _ = _padded_features(path, FEN)
    model = ExportModel(path)
    logits, _ = model.forward(batch, np.array([FEN]))
    wdl = _softmax(logits.astype(np.float64))[0]
    N.load_model(path)
    out, _ = N.eval_fen(FEN)
    assert np.max(np.abs(np.asarray(out) - wdl)) < 1e-5


def test_select_cap_keeps_every_game_and_respects_cap():
    gh = np.array([10, 10, 10, 10, 10, 20, 20, 30], dtype=np.uint64)
    keep = _select_cap(gh, 2)
    assert len(keep) == 5
    assert set(gh[keep]) == {10, 20, 30}
    assert np.array_equal(keep, _select_cap(gh, 2))
    for g in (10, 20, 30):
        assert (gh[keep] == g).sum() <= 2


def test_ece_and_wdl_metrics_validate_perfect_and_overconfident():
    targets = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    perfect = targets * 20.0
    m = wdl_metrics(perfect, targets)
    assert m["ce"] < 0.02
    assert m["ece_expected_score"] < 0.05
    assert m["accuracy_argmax"] == 1.0

    wrong = np.zeros_like(perfect)
    wrong[:, 0] = 10.0
    m2 = wdl_metrics(wrong, targets)
    assert m2["ce"] > m["ce"]
    assert _ece(np.array([0.5]), np.array([0.2])) == pytest.approx(0.3)


def test_policy_metrics_agreement_and_phase_split():
    fens = np.array([
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "8/5pk1/3p4/8/8/4P3/5PK1/8 w - - 0 60",
    ])
    z = {
        "pol_len": np.array([2, 2], dtype=np.int64),
        "pol_idx": np.array([[0, 1], [2, 3]], dtype=np.int64),
        "pol_prob": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        "ply": np.array([5, 60], dtype=np.int64),
        "fens": fens,
    }
    logits = np.zeros((2, 8), dtype=np.float64)
    logits[0, [0, 1]] = [3.0, 0.0]
    logits[1, [2, 3]] = [0.0, 3.0]
    p = policy_metrics(logits, z, seed=1)
    assert p["top1"] == 1.0
    assert p["top3"] == 1.0
    assert p["mrr"] == 1.0
    assert p["n"] == 2
    assert "opening" in p["phases"] and "endgame" in p["phases"]


def test_phase11_build_arms_groups_budgets_by_engine_configuration():
    def record(tc, elo):
        return {"model": "m.npz", "style_enabled": False, "objective_margin_cp": 0,
                "time_control": tc, "games": 96, "elo": elo,
                "elo_ci95_lower": elo - 30, "elo_ci95_upper": elo + 30,
                "forfeits_or_illegal": 0, "timing_overruns": 0}
    arms = build_arms([
        record({"mode": "nodes", "nodes": 12000}, 10.0),
        record({"mode": "movetime", "movetime_ms": 100}, 5.0),
    ])
    assert len(arms) == 1
    assert set(arms[0]["budgets"]) == {"nodes12000", "movetime100"}
    assert arms[0]["budgets"]["nodes12000"]["elo"] == 10.0
    assert arms[0]["budgets"]["movetime100"]["elo"] == 5.0


def _arm(model, budgets):
    return {"arm_id": model, "model": model, "style_enabled": True,
            "objective_margin_cp": 40, "budgets": budgets}


def _budget(elo, half):
    return {"games": 96, "elo": elo, "ci95_lower": elo - half, "ci95_upper": elo + half,
            "forfeits_or_illegal": 0, "timing_overruns": 0}


def test_phase11_promotion_requires_both_confirmation_budgets():
    good = _arm("fake/model.npz", {"nodes12000": _budget(40, 20), "movetime100": _budget(30, 15)})
    d = promotion_decision([good])
    assert d["decision"] == "promotion"
    assert d["promoted_candidates"] == ["fake/model.npz"]

    weak = _arm("fake/weak.npz", {"nodes12000": _budget(40, 20), "movetime100": _budget(10, 20)})
    d = promotion_decision([weak])
    assert d["decision"] == "no_promotion"
    assert not d["arms"]["fake/weak.npz"]["checks"]["movetime100"]["pass"]

    missing = _arm("fake/missing.npz", {"nodes6000": _budget(50, 5)})
    d = promotion_decision([missing])
    assert d["decision"] == "no_promotion"
    assert not d["arms"]["fake/missing.npz"]["checks"]["nodes12000"]["available"]


def test_phase11_promotion_blocks_material_gm_identity_regression():
    good = _arm("cap32_candidate", {"nodes12000": _budget(40, 20), "movetime100": _budget(30, 15)})
    gm = {"datasets": {"gm_v3_test": {"models": {
        "phase5_official": {"policy": {"top1": 0.30}},
        "cap32_candidate": {"policy": {"top1": 0.20}},
    }}}}
    d = promotion_decision([good], gm)
    assert d["decision"] == "no_promotion"
    assert d["arms"]["cap32_candidate"]["checks"]["gm_identity"]["pass"] is False


def test_margin_parser_distinguishes_style_and_objective_only():
    assert _margin_from_command(["python", "-m", "novazero.uci", "--style", "s.npz"]) == 40
    assert _margin_from_command(["python", "-m", "novazero.uci", "--no-style"]) == 0
    assert _margin_from_command(["python", "-m", "novazero.uci", "--style", "s.npz",
                                 "--opt", "ObjectiveMarginCp=15"]) == 15
