import json
from pathlib import Path

import chess
import numpy as np
import pytest

from novazero import board as B
from novazero import native as N
from novazero import phase5_search as PS
from novazero import phase5_release as PR
from novazero.encoding import legal_policy_map
from novazero.features import (
    NUM_FEATURES,
    NUM_FEATURES_V2,
    NUM_FEATURES_V2_PADDED,
    extract_features,
    extract_features_v2,
)
from novazero.gm_data import features_chess_v2
from novazero.human_data import features_chess
from novazero.model_eval import ModelEvaluator
from novazero.phase5_calibrate import _ce, fit_temperature
from novazero.phase5_eval import forward, load_export, pad_features

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "artifacts/phase5/models_calibrated/h32/model_export.npz"
CANDIDATE_SRC = ROOT / "artifacts/phase5/models/h32/model_export.npz"
RELEASE_CFG = ROOT / "configs/phase5_release.yaml"
RELEASE = ROOT / "release/NovaZero2_GMStyle"


def _random_positions(n: int, seed: int = 3) -> list[chess.Board]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        bd = chess.Board()
        for _ in range(int(rng.integers(0, 50))):
            moves = list(bd.legal_moves)
            if not moves or bd.is_game_over():
                break
            bd.push(moves[int(rng.integers(0, len(moves)))])
        out.append(bd)
    return out


def test_v2_feature_layout_in_range_consistent_and_symmetric():
    for bd in _random_positions(40):
        v2 = extract_features_v2(B.Board(bd.fen()))
        gm = features_chess_v2(bd)
        assert v2 == gm
        assert len(v2) == len(set(v2))
        assert v2 and max(v2) < NUM_FEATURES_V2
        assert max(v2) < NUM_FEATURES_V2_PADDED - 1
        # side to move is canonical own side: no square may index past the HalfKP block
        assert all(0 <= f < NUM_FEATURES_V2 for f in v2)
        # canonical HalfKP features are invariant under vertical mirror + colour swap
        flipped = bd.mirror()
        assert extract_features_v2(B.Board(flipped.fen())) == v2


def test_v1_legacy_feature_layout_unchanged_for_old_weights():
    for bd in _random_positions(20):
        assert extract_features(B.Board(bd.fen())) == features_chess(bd)
        assert all(0 <= f < NUM_FEATURES for f in features_chess(bd))


def test_forward_pad_feature_is_masked():
    rng = np.random.default_rng(0)
    model = {
        "emb": rng.normal(size=(10, 4)).astype(np.float32),
        "b0": rng.normal(size=4).astype(np.float32),
        "w1": rng.normal(size=(4, 4)).astype(np.float32),
        "b1": rng.normal(size=4).astype(np.float32),
        "w_wdl": rng.normal(size=(4, 3)).astype(np.float32),
        "b_wdl": rng.normal(size=3).astype(np.float32),
        "w_pol": rng.normal(size=(4, 5)).astype(np.float32),
        "b_pol": rng.normal(size=5).astype(np.float32),
    }
    with_pad = np.array([[1, 9, 4]], dtype=np.int64)  # 9 == n_rows - 1 pad row
    without = np.array([[1, 4]], dtype=np.int64)
    wdl_a, pol_a = forward(model, with_pad, np.array([3]))
    wdl_b, pol_b = forward(model, without, np.array([2]))
    assert np.allclose(wdl_a, wdl_b)
    assert np.allclose(pol_a, pol_b)


@pytest.fixture(scope="module")
def candidate_native():
    assert CANDIDATE.exists(), "run novazero.phase5_calibrate first"
    N.load_model(str(CANDIDATE))
    return str(CANDIDATE)


def test_native_v2_eval_and_policy_match_python(candidate_native):
    ev = ModelEvaluator(candidate_native)
    assert ev.feature_version == 2
    data = np.load(ROOT / "artifacts/phase5/data_gm_v4/test.npz")
    rng = np.random.default_rng(4)
    for i in rng.choice(len(data["fens"]), 24, replace=False):
        fen = str(data["fens"][i])
        bd = B.Board(fen)
        w_nat, cp_nat = N.eval_fen(fen)
        assert np.max(np.abs(w_nat - ev.wdl(bd))) < 1e-5
        assert abs(cp_nat - ev.cp(bd)) < 1e-2
        pis = sorted(legal_policy_map(bd).keys())
        _, lgt = ev.forward_features(extract_features_v2(bd))
        nat = N.policy_logits(fen, pis)
        assert np.max(np.abs(lgt[pis] - nat)) < 1e-4


def test_native_v2_incremental_accumulator_matches_refresh(candidate_native):
    for fen in [B.START_FEN, B.PERFT_SUITE["kiwipete"][0], "1n2k3/8/8/8/8/8/p7/4K1n1 b - - 0 1"]:
        assert N.acc_selftest(fen, plies=80, seed=7) < 1e-4


def test_native_v2_search_is_legal_and_deterministic(candidate_native):
    cfg = {"node_limit": 800, "max_depth": 32, "time_limit": 0.0, "tt_bits": 12}
    r1 = N.search_ex(B.START_FEN, cfg)
    r2 = N.search_ex(B.START_FEN, cfg)
    assert r1["best_move"] == r2["best_move"]
    assert r1["best_move"] in B.Board().legal_moves()
    assert r1["nodes"] >= 800


def test_calibration_temperature_preserves_policy_and_improves_val():
    src = load_export(CANDIDATE_SRC)
    cal = load_export(CANDIDATE)
    assert cal["emb"].shape == (NUM_FEATURES_V2_PADDED, 32)
    assert np.array_equal(cal["emb"], src["emb"])
    assert np.array_equal(cal["w_pol"], src["w_pol"])
    ratio = cal["w_wdl"].ravel() / np.where(np.abs(src["w_wdl"].ravel()) > 1e-6, src["w_wdl"].ravel(), 1.0)
    mask = np.abs(src["w_wdl"].ravel()) > 1e-5
    assert np.ptp(ratio[mask]) < 1e-4
    calibration = json.loads((ROOT / "artifacts/phase5/eval/calibration.json").read_text())
    T = calibration["models"]["h32"]["temperature"]
    assert abs(ratio[mask].mean() - 1.0 / T) < 1e-3
    assert calibration["models"]["h32"]["test_ce_after"] < calibration["models"]["h32"]["test_ce_before"]
    val = np.load(ROOT / "artifacts/phase5/data_gm_v4/val.npz")
    logits, _ = forward(cal, val["features"].astype(np.int64), val["feat_len"].astype(np.int64))
    ce = _ce(logits, val["wdl"], 1.0)
    assert ce <= calibration["models"]["h32"]["val_ce_after"] + 1e-6


def test_fit_temperature_is_identity_boundary():
    logits = np.array([[2.0, 0.0, -1.0], [0.0, 0.5, 1.0]], dtype=np.float64)
    target = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T, ce = fit_temperature(logits, target)
    assert 0.1 < T < 4.0
    assert ce <= _ce(logits, target, 1.0) + 1e-9


def test_search_ablation_runner_smoke(candidate_native):
    openings = [["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]]
    rec = PS.match_variant(openings, {}, {"use_lmr": False}, nodes=300, max_depth=8,
                           max_plies=6, adjudicate_cp=150, games_per_opening=2)
    assert rec["games"] == 2
    assert rec["wins"] + rec["draws"] + rec["losses"] == 2
    assert rec["mean_nodes_per_game"] > 0


def test_phase5_data_manifest_leakage_and_integrity():
    manifest = json.loads((ROOT / "artifacts/phase5/data_gm_v4/manifest.json").read_text())
    leak = manifest["leakage_check"]
    assert leak["shared_players"] == 0
    assert leak["shared_position_clusters"] == 0
    assert leak["player_overlap_verified"] and leak["cluster_overlap_verified"]
    assert manifest["config"]["dataset"]["license"] == "CC0-1.0"
    assert manifest["revision"] == "nova-gm-cc0-v4"
    ev = json.loads((ROOT / "artifacts/phase5/eval/model_eval.json").read_text())
    assert ev["integrity"]["mismatches"] == 0
    h32 = ev["frozen_test"]["h32"]
    p4 = ev["frozen_test"]["phase4_primary"]
    assert h32["wdl"]["wdl_logloss"] < p4["wdl"]["wdl_logloss"]
    assert h32["policy"]["policy_top1"] > p4["policy"]["policy_top1"]
    assert ev["sealed_policy"]["h32"]["policy_top1"] > ev["sealed_policy"]["phase4_primary"]["policy_top1"]


def test_phase5_release_manifest_and_uci():
    import yaml
    cfg = yaml.safe_load(RELEASE_CFG.read_text())
    report = PR.verify(cfg)
    assert report["manifest_all_hashes_ok"], report["unlisted_files"]
    assert report["uci_id_ok"]
    assert report["uci_ready_ok"]
    assert report["uci_legal_move"]
    assert report["passed"]
    assert (RELEASE / "MODEL_CARD.md").exists()
    assert (RELEASE / "README.md").exists()
    assert (RELEASE / "LICENSE_AUDIT.md").exists()
