import ctypes

import numpy as np
import pytest

from novazero import board as B
from novazero import native as N
from novazero.data import load_split
from novazero.features import extract_features, extract_features_v2
from novazero.model_eval import ModelEvaluator
from novazero.phase9_investigate import apply_temperature, coherence, fit_temperature
from novazero.phase_signal import material_points, material_points_from_fen

PHASE9 = "artifacts/phase9/models"
FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9",
    "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 1",
    "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
]


def _fen_with_material(target: int) -> str:
    # kings on e8/e1, non-king pieces placed on free squares from a fixed layout
    pieces = [("Q", 9), ("R", 5), ("B", 3), ("N", 3), ("P", 1)]
    squares = [s for s in [f"{f}{r}" for r in range(8, 0, -1) for f in "abcdefgh"]]
    squares = [s for s in squares if s not in ("e1", "e8")]
    placement = {}
    i = 0
    remaining = target
    while remaining > 0:
        placed = False
        for p, v in pieces:
            if v <= remaining:
                sq = squares[i]
                i += 1
                placement[sq] = p
                remaining -= v
                placed = True
                break
        assert placed
    rows = []
    for r in range(8, 0, -1):
        row = ""
        for f in "abcdefgh":
            sq = f"{f}{r}"
            row += placement.get(sq, ("k" if sq == "e8" else "K" if sq == "e1" else "")) or "1"
        rows.append(row)
    return "/".join(rows) + " w - - 0 1"


def test_material_from_fen_ignores_side_and_castling_letters():
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert material_points_from_fen(fen) == 78
    # full-FEN parsing would wrongly count 'q' from KQkq and 'b' from black-to-move
    assert material_points(fen) != material_points_from_fen(fen)
    assert material_points(fen.split()[0]) == 78


def test_model_eval_material_matches_board_for_conditioned_models():
    for name in ("phase2", "piece4", "gate"):
        p = f"{PHASE9}/{name}/model_export.npz"
        ev = ModelEvaluator(p)
        for fen in FENS + [_fen_with_material(m) for m in (22, 44, 62)]:
            bd = B.Board(fen)
            wdl = ev.wdl(bd)
            feats = extract_features_v2(bd) if ev.feature_version == 2 else extract_features(bd)
            mat = material_points_from_fen(fen)
            p2, _ = ev.forward_features(feats, material=mat)
            assert np.max(np.abs(wdl - p2)) < 1e-6, (name, fen)


def test_native_expert_heads_match_numpy_across_buckets():
    fens = FENS + [_fen_with_material(m) for m in (22, 23, 44, 45, 62, 63)]
    for m in (22, 23, 44, 45, 62, 63):
        assert material_points_from_fen(_fen_with_material(m)) == m
    for name, n_experts, gated in (("shared", 0, False), ("phase2", 2, False),
                                   ("piece4", 4, False), ("gate", 2, True)):
        p = f"{PHASE9}/{name}/model_export.npz"
        info = N.load_model(p)
        assert info["wdl_experts"] == n_experts
        assert info["gated"] is gated
        ev = ModelEvaluator(p)
        for fen in fens:
            wdl_np = ev.wdl(B.Board(fen))
            out = (ctypes.c_float * 3)()
            cp = ctypes.c_float()
            rc = N.lib().nz_eval_fen(fen.encode(), out, ctypes.byref(cp))
            assert rc == 0
            assert np.max(np.abs(wdl_np - np.asarray(out))) < 1e-5, (name, fen)


def test_shared_model_clears_previous_experts():
    assert N.load_model(f"{PHASE9}/piece4/model_export.npz")["wdl_experts"] == 4
    info = N.load_model(f"{PHASE9}/shared/model_export.npz")
    assert info["wdl_experts"] == 0 and info["gated"] is False


def test_temperature_scaling_reduces_val_ce():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, size=2000)
    logits = np.eye(3)[labels] * 3.0 + rng.normal(0, 1.0, size=(2000, 3))
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    wdl = np.eye(3)[labels]
    t_over = fit_temperature(probs, wdl)
    ce_before = -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-9, 1)).mean()
    ce_after = -np.log(np.clip(apply_temperature(probs, t_over)[np.arange(len(labels)), labels],
                               1e-9, 1)).mean()
    # the synthetic logits are overconfident, so calibration softens them
    assert t_over <= 1.0
    assert ce_after <= ce_before + 1e-9

    soft = np.exp(np.eye(3)[labels] * 0.3 + (logits - np.eye(3)[labels] * 3.0))
    soft /= soft.sum(axis=1, keepdims=True)
    t_under = fit_temperature(soft, wdl)
    assert t_under > 1.0
    ce_soft = -np.log(np.clip(soft[np.arange(len(labels)), labels], 1e-9, 1)).mean()
    ce_soft_cal = -np.log(np.clip(apply_temperature(soft, t_under)[np.arange(len(labels)), labels],
                                  1e-9, 1)).mean()
    assert ce_soft_cal <= ce_soft + 1e-9


def test_coherence_reports_rank_correlation_and_flips():
    a = np.array([100.0, 200.0, -100.0, -200.0, 50.0, -50.0])
    b = np.array([80.0, 240.0, -120.0, -180.0, 60.0, -10.0])
    out = coherence(a, b)
    assert out["spearman_rho"] == pytest.approx(1.0)
    assert out["big_flip_frac"] == 0.0
    out2 = coherence(np.array([100.0, -100.0, 0.0]), np.array([-100.0, 100.0, 0.0]))
    assert out2["spearman_rho"] == pytest.approx(-1.0)
    assert out2["big_flip_frac"] > 0.0


def test_expert_routing_supports_general_expert_counts():
    from novazero.phase_signal import (MAX_EXPERTS, expert_array, expert_cut_points,
                                       expert_id)

    for n in (1, 2, 3, 4, 5, 8, MAX_EXPERTS):
        cuts = expert_cut_points(n)
        assert len(cuts) == n - 1
        assert list(cuts) == sorted(set(cuts))
        assert all(0 <= c < 78 for c in cuts)
        mats = np.arange(79, dtype=np.int64)
        ids = expert_array(mats, n)
        assert ids.min() == 0 and ids.max() == n - 1
        assert set(ids.tolist()) == set(range(n))
        assert [expert_id(int(m), n) for m in range(79)] == ids.tolist()
    assert expert_cut_points(2) == (22,)
    assert expert_cut_points(4) == (22, 44, 62)
    assert expert_cut_points(5) == (22, 44, 62, 70)
    with pytest.raises(ValueError):
        expert_cut_points(MAX_EXPERTS + 1)


@pytest.mark.parametrize("n_experts,gate_hidden", [(3, 0), (5, 0), (3, 4)])
def test_general_expert_counts_native_numpy_parity(tmp_path, n_experts, gate_hidden):
    import torch

    from novazero.model import NovaNet
    from novazero.train import export_numpy

    torch.manual_seed(17 * n_experts + gate_hidden)
    model = NovaNet(hidden=8, hidden2=8, bias_init=0.25, init_scale=0.05,
                    num_features=41601, wdl_experts=n_experts, gate_hidden=gate_hidden)
    with torch.no_grad():
        if n_experts > 1:
            for i, head in enumerate(model.wdl):
                head.bias.copy_(torch.tensor([0.5 * i - 1.0, 0.2, 1.0 - 0.4 * i]))
        if gate_hidden > 0:
            model.gate[0].weight.fill_(0.1)
            model.gate[0].bias.zero_()
            model.gate[2].weight.fill_(0.3)
            model.gate[2].bias.zero_()
    path = tmp_path / f"m_{n_experts}_{gate_hidden}.npz"
    export_numpy(model, str(path))
    ev = ModelEvaluator(str(path))
    info = N.load_model(str(path))
    assert info["wdl_experts"] == n_experts
    assert info["gated"] is bool(gate_hidden)
    for m in (22, 23, 44, 45, 62, 63, 70, 71, 78):
        fen = _fen_with_material(m)
        assert material_points_from_fen(fen) == m
        np_wdl = ev.wdl(B.Board(fen))
        nat_wdl, _ = N.eval_fen(fen)
        np.testing.assert_allclose(nat_wdl, np_wdl, atol=3e-5, rtol=1e-4)


@pytest.mark.parametrize("gate_hidden", [0, 4])
def test_train_supports_general_expert_counts(tmp_path, gate_hidden):
    import json

    import yaml

    from novazero.train import train

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    for split, n in (("train", 64), ("val", 32)):
        features = np.full((n, 64), 41600, dtype=np.uint16)
        features[:, :8] = rng.integers(0, 40000, size=(n, 8)).astype(np.uint16)
        wdl = np.eye(3, dtype=np.float32)[rng.integers(0, 3, size=n)]
        pol_idx = rng.integers(0, 1858, size=(n, 4)).astype(np.uint16)
        pol_prob = np.full((n, 4), 0.25, dtype=np.float32)
        fens = np.asarray([FENS[i % len(FENS)] for i in range(n)])
        np.savez(
            data_dir / f"{split}.npz",
            features=features, feat_len=np.full(n, 8, dtype=np.uint8), wdl=wdl,
            pol_idx=pol_idx, pol_prob=pol_prob, pol_len=np.full(n, 4, dtype=np.uint16),
            fens=fens,
        )
    (data_dir / "manifest.json").write_text(json.dumps({"revision": f"tiny-phase9-{gate_hidden}"}))
    cfg = {
        "seed": 7, "device": "cpu",
        "data": {"out_dir": str(data_dir), "prepared": True},
        "model": {"features": 41601, "H": 8, "H2": 8, "bias_init": 0.25, "init_scale": 0.05,
                  "sparse_grad": False, "wdl_experts": 3, "gate_hidden": gate_hidden},
        "train": {"batch_size": 16, "epochs": 1, "lr": 0.01, "weight_decay": 0.0,
                  "wdl_weight": 1.0, "policy_weight": 1.0, "train_policy": True,
                  "grad_clip": 1.0, "amp": False, "max_steps": 3, "log_every": 1,
                  "checkpoint_every": 1, "select_metric": "wdl",
                  "out_dir": str(tmp_path / f"run{gate_hidden}")},
    }
    cfg_path = tmp_path / f"cfg{gate_hidden}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    summary = train(str(cfg_path))
    assert summary["steps"] == 3
    ev = ModelEvaluator(str(tmp_path / f"run{gate_hidden}" / "model_export.npz"))
    assert ev.wdl_experts == 3
    assert ev.gated is bool(gate_hidden)
    wdl = ev.wdl(B.Board(FENS[0]))
    assert wdl.shape == (3,) and np.isfinite(wdl).all()
    assert wdl.sum() == pytest.approx(1.0, abs=1e-5)


def test_uci_usestyle_toggle_disables_and_restores_style():
    from novazero.uci import UCIEngine

    eng = UCIEngine(model="release/NovaZero2_GMStyle/weights/nnue_primary.npz",
                    second_model=None,
                    style="artifacts/phase8/style_gm_v4/style_net.npz",
                    depth=2)
    lines = []
    eng.handle("uci", lines.append)
    eng.handle("isready", lines.append)
    assert eng._engine is not None and eng._engine.style is not None
    assert eng._engine.objective_margin_cp == 40
    eng.handle("setoption name UseStyle value false", lines.append)
    eng.handle("position startpos", lines.append)
    best_off = eng.handle("go depth 2", lines.append)[1]
    assert eng._engine.style is None
    assert eng._engine.objective_margin_cp == 0
    assert eng._engine.refine_root_moves == 0
    eng.handle("setoption name UseStyle value true", lines.append)
    best_on = eng.handle("go depth 2", lines.append)[1]
    assert eng._engine.style is not None
    assert eng._engine.objective_margin_cp == 40
    assert best_off and best_on


def test_gauntlet_movetime_ms_alias_and_labels():
    from novazero.gauntlet import time_control_label, time_control_mode

    tc = {"mode": "movetime_ms", "movetime_ms": 100}
    assert time_control_mode(tc) == "movetime"
    assert time_control_label(tc) == "100ms/move"
    assert time_control_label({"mode": "movetime", "movetime_ms": 50}) == "50ms/move"
    assert time_control_label({"mode": "nodes", "nodes": 6000}) == "6000 nodes/move"
    assert time_control_label({"mode": "clock", "base_ms": 1000, "inc_ms": 10}) == "1000+10"
