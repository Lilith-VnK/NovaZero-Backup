import json
import os

import numpy as np
import pytest

from novazero import board as B
from novazero import native as N
from novazero.encoding import legal_policy_map
from novazero.rl import run_rl, selfplay_samples_to_split
from novazero.selfplay import run_selfplay_cfg

MODEL = "artifacts/smoke/model_export.npz"


def _small_selfplay_cfg(tmp_path):
    return {
        "model": MODEL,
        "out_dir": str(tmp_path / "sp"),
        "games": 2,
        "sims": 8,
        "cpuct": 1.5,
        "dirichlet_alpha": 0.3,
        "dirichlet_eps": 0.25,
        "temp_moves": 4,
        "temperature": 1.0,
        "max_plies": 12,
        "seed": 5,
        "threads": 1,
    }


def test_selfplay_samples_are_valid(tmp_path):
    meta = run_selfplay_cfg(_small_selfplay_cfg(tmp_path))
    assert meta["games"] == 2
    assert meta["samples"] > 0
    assert os.path.exists(os.path.join(meta["samples_path"]))
    with open(meta["samples_path"]) as f:
        lines = [json.loads(l) for l in f if l.strip()]
    assert len(lines) == meta["samples"]
    for rec in lines:
        bd = B.Board(rec["fen"])
        pmap = legal_policy_map(bd)
        assert rec["result"] in (0.0, 0.5, 1.0)
        assert rec["policy"], rec
        probs = [p for _, p in rec["policy"]]
        assert abs(sum(probs) - 1.0) < 1e-3
        for pi, p in rec["policy"]:
            assert pi in pmap and p >= 0.0
    split = selfplay_samples_to_split(meta["samples_path"])
    assert split["features"].shape[1] == 32
    assert split["pol_idx"].shape[1] == 220
    assert np.allclose(split["wdl"].sum(1), 1.0, atol=1e-4)


def _rl_cfg(tmp_path, lr=0.0003, steps=3):
    sp = _small_selfplay_cfg(tmp_path)
    sp["out_dir"] = str(tmp_path / "rl_sp")
    sp["max_plies"] = 10
    return {
        "seed": 3,
        "device": "cpu",
        "model_pt": "artifacts/smoke/model.pt",
        "model_npz": MODEL,
        "selfplay": sp,
        "data": {"dir": "artifacts/data_smoke", "replay_fraction": 0.5, "max_replay": 200},
        "rl": {"steps": steps, "batch_size": 32, "lr": lr, "weight_decay": 0.0,
               "wdl_weight": 1.0, "policy_weight": 1.0, "grad_clip": 1.0, "eval_every": steps,
               "out_dir": str(tmp_path / "rl")},
    }


def test_rl_cycle_writes_metrics_and_gate_decision(tmp_path):
    summary = run_rl(_rl_cfg(tmp_path))
    assert summary["rl_rows"] > 0
    assert os.path.exists(os.path.join(tmp_path / "rl", "metrics.json"))
    assert os.path.exists(summary["model_path"])
    assert os.path.exists(summary["export_path"])
    assert isinstance(summary["promoted"], bool)
    if summary["promoted"]:
        assert summary["gate"]["best_gate"] < summary["gate"]["base_gate"]
    else:
        assert summary["gate"]["best_gate"] >= summary["gate"]["base_gate"] - 1e-9
    N.load_model(summary["export_path"])
    wdl, _ = N.eval_fen(B.START_FEN)
    assert abs(float(wdl.sum()) - 1.0) < 1e-4


def test_rl_gate_rejects_unchanged_weights(tmp_path):
    summary = run_rl(_rl_cfg(tmp_path / "zero", lr=0.0, steps=2))
    assert summary["promoted"] is False
    assert abs(summary["gate"]["improvement"]) < 1e-6
