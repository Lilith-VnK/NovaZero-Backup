"""Tests for the Phase 13 engine (king-relative NNUE), datasets and preservation manifest."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import chess
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "experimental/phase13/engine/nz13"
MODELS = REPO / "artifacts/phase13/models"
BUCKET_MODEL = MODELS / "kb1_h256/nnue_hkp.nz13"
HYBRID_MODEL = MODELS / "exp_hyb_h128/nnue_hkp.nz13"
EXPANDED = REPO / "artifacts/phase13/datasets/expanded_sf10"
MANIFEST = REPO / "artifacts/phase13/preservation/baseline_hashes.json"


class Engine:
    def __init__(self, model: Path):
        env = os.environ.copy()
        env["NZ13_EVALFILE"] = str(model)
        self.p = subprocess.Popen([str(ENGINE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)

    def send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def until(self, prefix: str, limit: int = 4000) -> str:
        for _ in range(limit):
            line = self.p.stdout.readline()
            assert line, "engine closed stdout"
            if line.startswith(prefix):
                return line.strip()
        raise AssertionError(f"no line starting with {prefix!r}")

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def test_perft_values():
    expected = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
    ]
    eng = Engine(BUCKET_MODEL)
    try:
        for fen, depth, nodes in expected:
            eng.send(f"position fen {fen}")
            eng.send(f"perft {depth}")
            assert int(eng.until("perft").split()[-1]) == nodes, (fen, depth)
    finally:
        eng.close()


def test_bucket_model_eval_matches_numpy_and_incremental():
    from experimental.phase13.tools import train_hkp as T
    T.set_buckets(1)
    w = T.load_nnue_numpy(str(BUCKET_MODEL))
    z = np.load(REPO / "artifacts/phase12/datasets/nnue_sf10/val.npz", allow_pickle=True)
    fens = [str(x) for x in z["fens"][:16]]
    ref = T.forward_numpy(w, T.extract_features(fens, 1))
    eng = Engine(BUCKET_MODEL)
    try:
        diffs = []
        for fen, r in zip(fens, ref):
            eng.send(f"position fen {fen}")
            eng.send("eval")
            diffs.append(abs(float(eng.until("NNUE eval").split()[2]) - float(r)))
        assert max(diffs) < 1.0, diffs
        line = "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5"
        b = chess.Board()
        for u in line.split():
            b.push_uci(u)
        eng.send(f"position fen {b.fen()}")
        eng.send("eval")
        fresh = float(eng.until("NNUE eval").split()[2])
        eng.send(f"position startpos moves {line}")
        eng.send("eval")
        inc = float(eng.until("NNUE eval").split()[2])
        assert abs(fresh - inc) < 0.01, (fresh, inc)
    finally:
        eng.close()


def test_hybrid_model_eval_matches_numpy():
    assert HYBRID_MODEL.exists()
    from experimental.phase13.tools import train_hkp as T
    T.set_buckets(-1)
    w = T.load_nnue_numpy(str(HYBRID_MODEL))
    z = np.load(REPO / "artifacts/phase12/datasets/nnue_sf10/val.npz", allow_pickle=True)
    fens = [str(x) for x in z["fens"][:16]]
    ref = T.forward_numpy(w, T.extract_hybrid(fens))
    eng = Engine(HYBRID_MODEL)
    try:
        diffs = []
        for fen, r in zip(fens, ref):
            eng.send(f"position fen {fen}")
            eng.send("eval")
            diffs.append(abs(float(eng.until("NNUE eval").split()[2]) - float(r)))
        assert max(diffs) < 1.0, diffs
    finally:
        eng.close()


def test_search_deterministic_fixed_nodes():
    out = []
    for _ in range(2):
        eng = Engine(HYBRID_MODEL if HYBRID_MODEL.exists() else BUCKET_MODEL)
        try:
            eng.send("position startpos moves d2d4 d7d5 c2c4")
            eng.send("go nodes 4000")
            out.append(eng.until("bestmove"))
        finally:
            eng.close()
    assert out[0] == out[1]


def test_invalid_position_does_not_kill_engine():
    eng = Engine(BUCKET_MODEL)
    try:
        eng.send("position fen not_a_fen")
        eng.send("isready")
        assert eng.until("readyok") == "readyok"
        eng.send("position startpos")
        eng.send("eval")
        eng.until("NNUE eval")
    finally:
        eng.close()


def test_expanded_dataset_manifest_and_leakage():
    m = json.loads((EXPANDED / "manifest.json").read_text())
    z = np.load(EXPANDED / "train.npz", allow_pickle=True)
    assert len(z["fens"]) == m["rows"]
    assert m["unique_fens"] == m["rows"]
    assert m["teacher"]["depth"] == 10
    assert m["leakage_vs_eval_sets"]["artifacts/phase12/datasets/nnue_sf10/val.npz"] == 0
    assert m["leakage_vs_eval_sets"]["artifacts/phase12/datasets/nnue_sf10/test_v4.npz"] == 0
    assert m["leakage_vs_eval_sets"]["artifacts/phase12/datasets/nnue_sf10/test_b3.npz"] == 0
    assert all(v == 0 for v in m["leakage_vs_eval_sets"].values()), m["leakage_vs_eval_sets"]
    clean = np.load(REPO / "artifacts/phase13/datasets/test_b4_clean.npz", allow_pickle=True)
    train_set = set(str(x) for x in z["fens"])
    assert not (train_set & set(str(x) for x in clean["fens"]))


def test_phase12_baseline_hashes_preserved():
    doc = json.loads(MANIFEST.read_text())
    assert len(doc) > 800
    for rel, meta in doc.items():
        p = REPO / rel
        assert p.exists(), rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"], rel


def test_configs_and_promotion_decision_machine_readable():
    from experimental.phase13.tools import train_hkp
    cfg = train_hkp.load_config(str(REPO / "configs/phase13_expanded_hyb_h128.yaml"))
    assert cfg["variants"] == "exp_hyb_h128"
    assert cfg["king_buckets"] == -1
    assert cfg["train_split"] == "train_expanded"
    assert cfg["epochs"] == 12
    dec = json.loads((REPO / "artifacts/phase13/promotion_decision.json").read_text())
    assert dec["decision"] in ("promote_recommended", "no_promotion")
    assert dec["official_release_modified"] is False
    assert dec["candidate"]["model"] == "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13"
    assert (REPO / dec["candidate"]["model"]).exists()
    summary = json.loads((REPO / "artifacts/phase13/results_summary.json").read_text())
    assert summary["decision"] == dec["decision"]


def test_phase13_benchmarks_integrity_and_legal_pgn():
    import chess.pgn
    bdir = REPO / "artifacts/phase13/benchmarks"
    jsons = sorted(bdir.glob("*.json"))
    assert len(jsons) >= 10
    for jf in jsons:
        d = json.loads(jf.read_text())
        pgn = jf.with_suffix(".pgn")
        assert pgn.exists(), pgn.name
        games = 0
        with open(pgn) as fh:
            while True:
                g = chess.pgn.read_game(fh)
                if g is None:
                    break
                games += 1
                board = g.board()
                for mv in g.mainline_moves():
                    board.push(mv)
        assert games == d["wins"] + d["draws"] + d["losses"], jf.name
        assert games == len(d["records"]), jf.name
        assert d.get("overruns", 0) == 0, jf.name
        assert d.get("candidate_forfeits", 0) == 0, jf.name
