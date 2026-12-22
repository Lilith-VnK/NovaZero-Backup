"""Tests for the Phase 12 experimental engine, model format and dataset manifest."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import chess
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "experimental/phase12/engine/nz12"
MODEL = REPO / "artifacts/phase12/models/main/nnue768_main.nz12"
DATASET = REPO / "artifacts/phase12/datasets/nnue_sf10"
MANIFEST = REPO / "artifacts/phase12/preservation/baseline_hashes.json"


class Engine:
    def __init__(self, model: Path | None = None):
        env = os.environ.copy()
        if model is not None:
            env["NZ12_EVALFILE"] = str(model)
        self.p = subprocess.Popen([str(ENGINE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1, env=env)

    def send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def until(self, prefix: str, timeout_lines: int = 2000) -> str:
        for _ in range(timeout_lines):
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


def test_nz12_header_and_shape():
    from experimental.phase12.tools.train import load_nnue_numpy
    w = load_nnue_numpy(str(MODEL))
    assert w["emb"].shape[0] == 1536
    assert w["emb"].shape[1] == w["b0"].shape[0]
    assert w["w1"].shape[1] == w["emb"].shape[1]
    assert w["scale"] == pytest.approx(100.0)


def test_engine_eval_matches_numpy():
    from experimental.phase12.tools.train import forward_numpy, load_nnue_numpy
    z = np.load(DATASET / "val.npz", allow_pickle=True)
    fens = [str(x) for x in z["fens"][:16]]
    ref = forward_numpy(load_nnue_numpy(str(MODEL)), fens)
    eng = Engine(MODEL)
    try:
        eng.send("uci")
        eng.until("uciok")
        eng.send("isready")
        eng.until("readyok")
        diffs = []
        for fen, r in zip(fens, ref):
            eng.send(f"position fen {fen}")
            eng.send("eval")
            got = float(eng.until("NNUE eval").split()[2])
            diffs.append(abs(got - float(r)))
        assert max(diffs) < 1.0, diffs
    finally:
        eng.close()


def test_perft_values():
    expected = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
    ]
    eng = Engine(MODEL)
    try:
        for fen, depth, nodes in expected:
            eng.send(f"position fen {fen}")
            eng.send(f"perft {depth}")
            line = eng.until("perft")
            assert int(line.split()[-1]) == nodes, (fen, depth, line)
    finally:
        eng.close()


def test_search_deterministic_fixed_nodes():
    results = []
    for _ in range(2):
        eng = Engine(MODEL)
        try:
            eng.send("uci")
            eng.until("uciok")
            eng.send("isready")
            eng.until("readyok")
            eng.send("position startpos moves e2e4 e7e5")
            eng.send("go nodes 3000")
            results.append(eng.until("bestmove"))
        finally:
            eng.close()
    assert results[0] == results[1]


def test_invalid_position_does_not_kill_engine():
    eng = Engine(MODEL)
    try:
        eng.send("uci")
        eng.until("uciok")
        eng.send("position fen not_a_fen")
        eng.send("isready")
        assert eng.until("readyok") == "readyok"
        eng.send("position startpos")
        eng.send("eval")
        eng.until("NNUE eval")
    finally:
        eng.close()


def test_dataset_manifest_provenance():
    m = json.loads((DATASET / "manifest.json").read_text())
    assert m["teacher"]["depth"] == 10
    for split in ("train", "val", "test_v4", "test_b3", "test_b4"):
        s = m["splits"][split]
        z = np.load(DATASET / f"{split}.npz", allow_pickle=True)
        assert len(z["fens"]) == s["rows"]
        assert s["cp_mean"] == pytest.approx(float(z["cp"].mean()), abs=0.01)
        assert set(s["phase_counts"]) <= {"0", "1", "2"}
    audit = m["data_audit"]["leakage"]
    assert audit["train∩val"] == 0
    assert audit["train∩test_v4"] == 0
    assert audit["train∩test_b3"] == 0


def test_official_release_hashes_preserved():
    assert MANIFEST.exists(), "phase12 baseline manifest missing"
    doc = json.loads(MANIFEST.read_text())
    files = doc.get("files", doc)
    checked = 0
    for rel, meta in files.items():
        want = meta["sha256"] if isinstance(meta, dict) else meta
        p = REPO / rel
        assert p.exists(), rel
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got == want, rel
        checked += 1
    assert checked > 0
