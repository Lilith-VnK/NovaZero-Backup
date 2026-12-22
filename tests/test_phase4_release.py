import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from novazero import board as B
from novazero import gauntlet as G
from novazero import human_eval as HE
from novazero import sealed as S
from novazero.release import verify_release
from novazero.uci import UCIEngine

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release/NovaZero1_GMStyle"
STOCKFISH = ROOT / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal"


def test_sprt_math():
    assert G.elo_to_score(0.0) == 0.5
    for elo in (-200.0, -50.0, 0.0, 75.0, 300.0):
        assert abs(G.score_to_elo(G.elo_to_score(elo)) - elo) < 1e-6
    lower, upper = G.sprt_bounds(0.05, 0.05)
    assert abs(upper - math.log(19.0)) < 1e-9
    assert abs(lower + math.log(19.0)) < 1e-9

    llr_win = G.sprt_llr(20, 0, 0, -50.0, 50.0)
    llr_loss = G.sprt_llr(0, 0, 20, -50.0, 50.0)
    llr_even = G.sprt_llr(5, 10, 5, -50.0, 50.0)
    assert G.sprt_decision(llr_win, lower, upper) == "accept_h1"
    assert G.sprt_decision(llr_loss, lower, upper) == "accept_h0"
    assert G.sprt_decision(llr_even, lower, upper) == "continue"

    elo, ci = G.elo_estimate(5, 10, 5)
    assert abs(elo) < 1e-6
    assert ci > 0
    elo, _ = G.elo_estimate(10, 0, 0)
    assert elo > 600


def test_uci_protocol_and_legal_move():
    eng = UCIEngine(
        str(ROOT / "artifacts/rl_smoke/promoted/model_export.npz"),
        str(ROOT / "artifacts/smoke/model_export.npz"),
        str(ROOT / "artifacts/phase3/style/style_net.npz"),
        movetime_ms=40,
    )
    lines = []
    eng.handle("uci", out=lines.append)
    assert "id name NovaZero1_GMStyle" in lines
    assert "uciok" in lines
    eng.handle("isready", out=lines.append)
    assert "readyok" in lines
    eng.handle("setoption name UseStyle value false", out=lines.append)
    eng.handle("position startpos moves e2e4 e7e5", out=lines.append)
    keep, best = eng.handle("go movetime 40", out=lines.append)
    assert keep
    bd = B.Board(B.START_FEN)
    for token in ("e2e4", "e7e5"):
        for m in bd.legal_moves():
            if B.move_uci(m) == token:
                bd.make_move(m)
                break
    assert any(B.move_uci(m) == best for m in bd.legal_moves())
    assert any(line.startswith("info depth") for line in lines)


def test_release_manifest_and_uci():
    cfg = yaml.safe_load((ROOT / "configs/phase4_release.yaml").read_text())
    report = verify_release(cfg)
    assert report["manifest_all_hashes_ok"], report["unlisted_files"]
    assert report["uci_id_ok"]
    assert report["uci_ready_ok"]
    assert report["uci_legal_move"]
    assert report["passed"]
    card = json.loads((RELEASE / "MODEL_CARD.json").read_text())
    assert card["name"] == "NovaZero1_GMStyle"
    assert "nnue_primary" in card["models"]
    assert card["evaluation"]["results"].get("phase4_sealed_test", {}).get("passed") is True
    audit = json.loads((RELEASE / "license_audit.json").read_text())
    statuses = {c["name"]: c["status"] for c in audit["components"]}
    assert any(v == "cleared" for k, v in statuses.items() if "Lichess" in k)
    assert any(v == "risk_flagged" for k, v in statuses.items() if "ChessFENS" in k)
    manifest = json.loads((RELEASE / "manifest.json").read_text())
    assert manifest["engine_uci_name"] == "NovaZero1_GMStyle"
    assert len(manifest["checkpoint_hashes"]) == 3
    assert "phase4_gauntlet" in manifest["reproduction_commands"]
    assert (RELEASE / "README.md").exists()
    assert (RELEASE / "MODEL_CARD.md").exists()
    assert (RELEASE / "LICENSES.md").exists()


def test_human_eval_small_sample():
    cfg = yaml.safe_load((ROOT / "configs/phase4_human_eval.yaml").read_text())
    cfg["agreement"]["max_positions"] = 40
    cfg["agreement"]["bootstrap"] = 50
    cfg["hybrid"]["max_positions"] = 2
    cfg["hybrid"]["search_depth"] = 2
    cfg["hybrid"]["verify_depth"] = 2
    res = HE.evaluate_human_likeness(cfg)
    style = res["gm_move_agreement"]["style_head"]["overall"]
    assert style["n"] == 40
    assert 0.0 <= style["top1"] <= 1.0
    assert style["top1_ci95"][0] <= style["top1"] <= style["top1_ci95"][1] + 1e-9
    assert res["gm_move_agreement"]["objective_policy"]["overall"]["n"] == 40
    assert set(res["gm_move_agreement"]["style_head"]["by_phase"]) == {"opening", "middlegame", "endgame"}
    assert 0.0 <= res["style_consistency"]["type_head"]["accuracy"] <= 1.0
    assert 0.0 <= res["no_self_harm"]["overall"]["hybrid_margin_violation_rate"] <= 1.0
    # JSON serialisable (no numpy scalar leakage).
    json.dumps(res)


def test_sealed_results_are_one_shot_and_passed():
    marker = ROOT / "artifacts/phase4/sealed_open.json"
    results = ROOT / "artifacts/phase4/sealed_results.json"
    assert marker.exists() and results.exists()
    res = json.loads(results.read_text())
    assert res["passed"] is True
    assert len(res["checks"]) == 16
    assert all(c["passed"] for c in res["checks"])
    cfg = yaml.safe_load((ROOT / "configs/phase4_prereg.yaml").read_text())
    assert res["sealed_sha256"] == cfg["sealed_sha256"]
    assert res["prereg_sha256"] == S.sha256_file(ROOT / cfg["prereg_doc"])
    # A second open must refuse.
    with pytest.raises(RuntimeError):
        S.open_sealed({**cfg, "marker": str(marker), "results": str(results),
                       "sealed_dataset": str(ROOT / cfg["sealed_dataset"])})


def test_sealed_open_guard_in_temp_dir(tmp_path):
    src = np.load(ROOT / "artifacts/phase4/sealed/sealed_test.npz")
    n = 12
    offs = src["legal_offsets"][: n + 1].astype(np.int32)
    li = src["legal_idx"][: int(offs[-1])].astype(np.int16)
    npz_path = tmp_path / "mini_sealed.npz"
    np.savez_compressed(
        npz_path,
        feats=src["feats"][:n], fens=src["fens"][:n], move_idx=src["move_idx"][:n],
        legal_offsets=offs, legal_idx=li, type_label=src["type_label"][:n],
        game_id=src["game_id"][:n], ply=src["ply"][:n], split_id=src["split_id"][:n],
    )
    he_cfg = yaml.safe_load((ROOT / "configs/phase4_human_eval.yaml").read_text())
    he_cfg["agreement"]["max_positions"] = n
    he_cfg["agreement"]["bootstrap"] = 20
    he_cfg["hybrid"]["max_positions"] = 1
    he_cfg["hybrid"]["search_depth"] = 1
    he_cfg["hybrid"]["verify_depth"] = 1
    he_cfg["seed"] = 5
    he_path = tmp_path / "he.yaml"
    he_path.write_text(yaml.safe_dump(he_cfg))
    cfg = {
        "sealed_dataset": str(npz_path),
        "sealed_sha256": S.sha256_file(npz_path),
        "human_eval_config": str(he_path),
        "seed": 5,
        "marker": str(tmp_path / "open.json"),
        "results": str(tmp_path / "results.json"),
        "thresholds": [
            {"name": "t1", "metric": "gm_move_agreement.style_head.overall.top1", "op": ">=", "value": 0.0},
            {"name": "t2", "metric": "no_self_harm.overall.hybrid_margin_violation_rate", "op": "<=", "value": 1.0},
        ],
    }
    res = S.open_sealed(cfg)
    assert res["passed"] is True
    assert Path(cfg["marker"]).exists()
    with pytest.raises(RuntimeError):
        S.open_sealed(cfg)
    # Hash mismatch must refuse before writing the marker.
    cfg2 = dict(cfg, marker=str(tmp_path / "open2.json"), sealed_sha256="0" * 64)
    with pytest.raises(SystemExit):
        S.open_sealed(cfg2)
    assert not Path(cfg2["marker"]).exists()


def test_gauntlet_single_game_smoke():
    rec = G.play_game(
        [str(RELEASE / "NovaZero1_GMStyle")], [str(STOCKFISH)],
        {"Skill Level": 0, "Threads": 1, "Hash": 16, "_name": "stockfish_skill0"},
        ["e2e4", "e7e5"], True,
        {"mode": "movetime", "movetime_ms": 15}, 6, 1,
    )
    assert rec["termination"] != ""
    assert rec["plies"] <= 6
    assert rec["nova_forfeit"] is False
    assert all(0 <= t < 1.0 for t in rec["nova_move_times"])
    assert rec["result"] in ("1-0", "0-1", "1/2-1/2")
