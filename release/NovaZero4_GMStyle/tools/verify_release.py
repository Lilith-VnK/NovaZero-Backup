#!/usr/bin/env python3
"""Verify the NovaZero4_GMStyle stable release package and runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import struct
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
EXPECTED_MODEL_SHA = "95c13d08ecd8cf96c18e31261edbcbf0d781cb98bc991d5d9589a74dd3242da3"
EXPECTED_ENGINE_SHA = "1b8a5594ccbd582c1ab7942474b6d1962e36837fb5600159a614416686b08623"
EXPECTED_MODEL_BYTES = 459560
EXPECTED_MODEL_PARAMS = 114881
PREVIOUS_RELEASE = REPO / "release" / "NovaZero3_GMStyle"
PREVIOUS_MANIFEST_SHA = "9ca31e9c9f5ede0a0ea129926e849e27a325af03aa2560241dfb81ad87e8380b"
PREVIOUS_HASHES_FILE = REPO / "reports" / "phase15_stable_promotion" / "previous_release_hashes.sha256"
PREVIOUS_SNAPSHOT = (
    REPO
    / "reports"
    / "phase15_stable_promotion"
    / "previous_release_snapshot"
    / "NovaZero3_GMStyle_phase13_snapshot.tar.gz"
)
PREVIOUS_SNAPSHOT_SHA = "2c3fbea9e3684e7a2bf2525ed21b59a1037f9df7ed5dae43f2a57e9cf10f514d"
RELEASE_CONFIG = REPO / "configs" / "stable_release.yaml"
STABLE_REGISTRY = REPO / "release" / "stable_release.json"
VERIFICATION_REPORT = "reports/phase15_stable_promotion/runtime_verification.json"

_LAST_WRAPPER: dict | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guard_no_optimize() -> None:
    if sys.flags.optimize:
        raise RuntimeError(
            "verify_release.py integrity checks rely on assert statements; "
            "run without python -O so failures cannot be stripped"
        )


class UciEngine:
    def __init__(self, cmd: list[str], env: dict[str, str] | None = None) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None
        assert self.proc.stdin is not None
        self.q: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read_stdout, daemon=True)
        self.reader.start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def send(self, command: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def read_until(self, predicate, timeout: float = 120.0) -> list[str]:
        lines: list[str] = []
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError(f"timeout waiting for engine output; got {lines[-5:]}")
            try:
                line = self.q.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"timeout waiting for engine output; got {lines[-5:]}"
                ) from exc
            if line is None:
                break
            lines.append(line)
            if predicate(line):
                return lines
        return lines

    def quit(self, timeout: float = 20.0) -> int:
        try:
            self.send("quit")
        except (BrokenPipeError, ValueError, OSError):
            pass
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            return -9


def parse_checksums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        digest, rel = raw.split(None, 1)
        out[rel.strip()] = digest
    return out


def check_files_and_manifest() -> dict:
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema"] == "novazero_release_manifest_v3"
    assert manifest["name"] == "NovaZero4_GMStyle"
    assert manifest["release_version"] == "4.0.0"
    assert manifest["status"] == "stable"
    assert manifest["source_phase"] == 15
    assert manifest["source_candidate"] == "phase15_e3"
    assert manifest["model"]["path"] == "weights/nnue_phase15_e3_shared_mirror_h128.nz15"
    assert manifest["model"]["sha256"] == EXPECTED_MODEL_SHA
    assert manifest["model"]["format"] == "NZ15NNU1"
    assert manifest["model"]["bytes"] == EXPECTED_MODEL_BYTES
    assert manifest["model"]["architecture"]["layout"] == "shared_mirror"
    assert manifest["model"]["architecture"]["activation"] == "relu"
    assert manifest["model"]["architecture"]["in_size"] == 864
    assert manifest["model"]["architecture"]["hidden"] == 128
    assert manifest["model"]["architecture"]["hidden2"] == 32
    assert manifest["model"]["architecture"]["params"] == EXPECTED_MODEL_PARAMS
    assert manifest["engine"]["path"] == "engine/nz15"
    assert manifest["engine"]["sha256"] == EXPECTED_ENGINE_SHA
    assert manifest["launcher"] == "NovaZero4_GMStyle"
    assert manifest["runtime_config"] == "config/runtime.json"

    files = manifest["release_files"]
    assert files, "manifest release_files empty"
    for rel, meta in files.items():
        path = ROOT / rel
        assert path.is_file(), f"listed release file missing: {rel}"
        assert path.stat().st_size == meta["bytes"], f"size mismatch for {rel}"
        assert sha256_file(path) == meta["sha256"], f"sha256 mismatch for {rel}"

    excluded = {"manifest.json"} if manifest.get("manifest_self_hash_excluded") is True else set()
    actual = set()
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in excluded or "__pycache__" in path.parts:
            continue
        actual.add(rel)
    assert actual == set(files), f"unlisted release files: {sorted(actual - set(files))}"

    checksums_path = ROOT / "checksums.sha256"
    assert checksums_path.is_file(), "checksums.sha256 missing"
    sums = parse_checksums(checksums_path)
    expected_sums = {rel: meta["sha256"] for rel, meta in files.items() if rel != "checksums.sha256"}
    assert sums == expected_sums, "checksums.sha256 does not match release files"

    ver = manifest.get("verification", {})
    assert ver.get("status") in {"PENDING", "PROMOTION_SUCCESS"}, ver
    if ver.get("status") == "PROMOTION_SUCCESS":
        assert ver.get("all_ok") is True, ver
        assert ver.get("exit_code") == 0, ver
        assert all(ver.get("summary", {}).values()), ver.get("summary")
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "files_verified": len(files),
        "unlisted_files": sorted(actual - set(files)),
        "checksums_file": "checksums.sha256",
        "checksums_entries": len(sums),
    }


def check_model_and_runtime_config() -> dict:
    cfg = json.loads((ROOT / "config" / "runtime.json").read_text())
    assert cfg["schema"] == "novazero_release_runtime_v1"
    assert cfg["release"] == "NovaZero4_GMStyle"
    assert cfg["release_version"] == "4.0.0"
    assert cfg["status"] == "stable"
    assert cfg["phase"] == 15
    assert cfg["source_candidate"] == "phase15_e3"
    assert cfg["model"] == "weights/nnue_phase15_e3_shared_mirror_h128.nz15"
    assert cfg["engine"] == "engine/nz15"
    assert cfg["model_sha256"] == EXPECTED_MODEL_SHA
    assert cfg["engine_sha256"] == EXPECTED_ENGINE_SHA
    assert cfg["env"].get("NZ15_EVALFILE") == cfg["model"]
    assert cfg["previous_release"] == "release/NovaZero3_GMStyle"

    model_path = ROOT / cfg["model"]
    raw = model_path.read_bytes()
    assert len(raw) == EXPECTED_MODEL_BYTES, len(raw)
    assert raw[:8] == b"NZ15NNU1", raw[:8]
    ver, in_size, hidden, hidden2, scale, act, layout = struct.unpack("<4if2i", raw[8:36])
    assert ver == 1, ver
    assert in_size == 864 and hidden == 128 and hidden2 == 32, (in_size, hidden, hidden2)
    assert scale == 100.0, scale
    assert act == 0, act  # ReLU
    assert layout == 2, layout  # shared_mirror
    params = in_size * hidden + hidden + hidden * hidden2 + hidden2 + hidden2 + 1
    assert params == EXPECTED_MODEL_PARAMS, params
    assert len(raw) == 36 + params * 4, len(raw)
    assert sha256_file(model_path) == EXPECTED_MODEL_SHA
    return {
        "model_format": "NZ15NNU1",
        "format_version": ver,
        "layout": "shared_mirror",
        "layout_id": layout,
        "activation": "relu",
        "activation_id": act,
        "in_size": in_size,
        "hidden": hidden,
        "hidden2": hidden2,
        "params": params,
        "bytes": len(raw),
        "sha256": EXPECTED_MODEL_SHA,
    }


def check_stable_registry() -> dict:
    manifest_sha256 = sha256_file(ROOT / "manifest.json")
    reg = json.loads(STABLE_REGISTRY.read_text())
    cfg = json.loads((ROOT / "config" / "runtime.json").read_text())
    assert reg["status"] == "stable"
    assert reg["official_release"] == "release/NovaZero4_GMStyle"
    assert reg["release_name"] == "NovaZero4_GMStyle"
    assert reg["release_version"] == "4.0.0"
    assert reg["source_phase"] == 15
    assert reg["source_candidate"] == "phase15_e3"
    assert reg["model"]["path"] == "release/NovaZero4_GMStyle/weights/nnue_phase15_e3_shared_mirror_h128.nz15"
    assert reg["model"]["sha256"] == EXPECTED_MODEL_SHA
    assert reg["model"]["format"] == "NZ15NNU1"
    assert reg["model"]["architecture"]["layout"] == "shared_mirror"
    assert reg["model"]["architecture"]["activation"] == "relu"
    assert reg["model"]["architecture"]["in_size"] == 864
    assert reg["model"]["architecture"]["hidden"] == 128
    assert reg["model"]["architecture"]["hidden2"] == 32
    assert reg["model"]["architecture"]["params"] == EXPECTED_MODEL_PARAMS
    assert reg["engine"]["path"] == "release/NovaZero4_GMStyle/engine/nz15"
    assert reg["engine"]["sha256"] == EXPECTED_ENGINE_SHA
    assert reg["engine"]["launcher"] == "release/NovaZero4_GMStyle/NovaZero4_GMStyle"
    assert reg["runtime_config"] == "release/NovaZero4_GMStyle/config/runtime.json"
    assert reg["manifest"] == "release/NovaZero4_GMStyle/manifest.json"
    assert reg["manifest_sha256"] == manifest_sha256
    assert reg["previous_release"]["name"] == "NovaZero3_GMStyle"
    assert reg["previous_release"]["path"] == "release/NovaZero3_GMStyle"
    assert reg["previous_release"]["status"] == "historical_preserved"
    assert reg["previous_release"]["manifest_sha256"] == PREVIOUS_MANIFEST_SHA
    assert reg["previous_release"]["snapshot_sha256"] == PREVIOUS_SNAPSHOT_SHA
    assert reg["verification_status"] in {"PENDING", "PROMOTION_SUCCESS"}
    assert reg["verification_report"] == VERIFICATION_REPORT
    assert reg["phase15_experimental_default"] is False

    import yaml

    ycfg = yaml.safe_load(RELEASE_CONFIG.read_text())
    assert ycfg["release_name"] == reg["release_name"] == "NovaZero4_GMStyle"
    assert str(ycfg["release_version"]) == reg["release_version"] == "4.0.0"
    assert ycfg["status"] == reg["status"] == "stable"
    assert ycfg["source_phase"] == reg["source_phase"] == 15
    assert ycfg["source_candidate"] == reg["source_candidate"] == "phase15_e3"
    assert ycfg["release_dir"] == reg["official_release"] == "release/NovaZero4_GMStyle"
    assert ycfg["model"] == reg["model"]["path"]
    assert ycfg["model_sha256"] == EXPECTED_MODEL_SHA
    assert ycfg["engine"] == reg["engine"]["path"]
    assert ycfg["engine_sha256"] == EXPECTED_ENGINE_SHA
    assert ycfg["previous_release"] == "release/NovaZero3_GMStyle"
    assert ycfg["previous_release_manifest_sha256"] == PREVIOUS_MANIFEST_SHA
    assert ycfg["previous_release_snapshot"] == (
        "reports/phase15_stable_promotion/previous_release_snapshot/"
        "NovaZero3_GMStyle_phase13_snapshot.tar.gz"
    )
    assert ycfg["previous_release_snapshot_sha256"] == PREVIOUS_SNAPSHOT_SHA
    assert cfg["previous_release"] == "release/NovaZero3_GMStyle"
    return {
        "registry_path": "release/stable_release.json",
        "official_release": reg["official_release"],
        "release_version": reg["release_version"],
        "stable_model": reg["model"]["path"],
        "stable_model_sha256": reg["model"]["sha256"],
        "manifest_sha256": manifest_sha256,
    }


def check_previous_release_preserved() -> dict:
    prev_manifest_path = PREVIOUS_RELEASE / "manifest.json"
    assert prev_manifest_path.is_file(), "previous release manifest missing"
    assert sha256_file(prev_manifest_path) == PREVIOUS_MANIFEST_SHA
    prev_manifest = json.loads(prev_manifest_path.read_text())
    assert prev_manifest["name"] == "NovaZero3_GMStyle"
    assert prev_manifest["release_version"] == "3.0.0"

    listed_verified = 0
    for rel, meta in prev_manifest["release_files"].items():
        path = PREVIOUS_RELEASE / rel
        assert path.is_file(), f"previous release file missing: {rel}"
        assert sha256_file(path) == meta["sha256"], f"previous release file changed: {rel}"
        listed_verified += 1

    assert PREVIOUS_HASHES_FILE.is_file(), "previous release hashes file missing"
    hashes = parse_checksums(PREVIOUS_HASHES_FILE)
    for rel, digest in hashes.items():
        path = PREVIOUS_RELEASE / rel
        assert path.is_file(), f"previous release file missing: {rel}"
        assert sha256_file(path) == digest, f"previous release hash mismatch: {rel}"

    assert PREVIOUS_SNAPSHOT.is_file(), "previous release snapshot missing"
    assert sha256_file(PREVIOUS_SNAPSHOT) == PREVIOUS_SNAPSHOT_SHA
    snapshot_files = 0
    with tarfile.open(PREVIOUS_SNAPSHOT, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = Path(member.name).relative_to("NovaZero3_GMStyle").as_posix()
            data = tf.extractfile(member)
            assert data is not None
            digest = hashlib.sha256(data.read()).hexdigest()
            current = PREVIOUS_RELEASE / rel
            assert current.is_file(), f"snapshot file missing in release: {rel}"
            assert sha256_file(current) == digest, f"snapshot differs from release: {rel}"
            snapshot_files += 1
    assert snapshot_files == len(hashes)

    for name in ("NovaZero1_GMStyle", "NovaZero2_GMStyle", "NovaZero3_GMStyle"):
        assert (REPO / "release" / name).is_dir(), f"historical release missing: {name}"

    return {
        "previous_release": "release/NovaZero3_GMStyle",
        "previous_release_name": prev_manifest["name"],
        "previous_release_phase": prev_manifest["phase"],
        "manifest_sha256": PREVIOUS_MANIFEST_SHA,
        "manifest_listed_files_verified": listed_verified,
        "snapshot": str(PREVIOUS_SNAPSHOT.relative_to(REPO)),
        "snapshot_sha256": PREVIOUS_SNAPSHOT_SHA,
        "snapshot_files_verified": snapshot_files,
        "byte_for_byte_preserved": True,
    }


def eval_position(engine: UciEngine, fen: str | None, moves: list[str]) -> int:
    if fen:
        engine.send(f"position fen {fen}")
    else:
        engine.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
    engine.send("eval")
    lines = engine.read_until(lambda line: line.startswith("NNUE eval "))
    for line in reversed(lines):
        if line.startswith("NNUE eval "):
            return int(line.split()[2])
    raise AssertionError(f"missing NNUE eval in {lines}")


def bestmove_from(engine: UciEngine, fen: str | None, moves: list[str], go: str) -> dict:
    if fen:
        engine.send(f"position fen {fen}")
    else:
        engine.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
    engine.send("go " + go)
    lines = engine.read_until(lambda line: line.startswith("bestmove "))
    best = None
    infos = []
    for line in lines:
        if line.startswith("info "):
            infos.append(line)
        elif line.startswith("bestmove "):
            best = line.split()[1]
    assert best is not None, f"no bestmove in {lines[-3:]}"
    return {"bestmove": best, "infos": infos, "raw_tail": lines[-3:]}


def check_uci_handshake_wrapper() -> dict:
    global _LAST_WRAPPER
    wrapper = str(ROOT / "NovaZero4_GMStyle")
    cfg = json.loads((ROOT / "config" / "runtime.json").read_text())
    model_abs = str((ROOT / cfg["model"]).resolve())
    engine = UciEngine([wrapper])
    engine.send("uci")
    lines = engine.read_until(lambda line: line == "uciok")
    assert lines and lines[-1] == "uciok", lines
    assert "id name NovaZero4_GMStyle" in lines, lines
    assert "id author NovaZero Phase 15" in lines, lines
    eval_opts = [l for l in lines if l.startswith("option name EvalFile ")]
    assert len(eval_opts) == 1, eval_opts
    assert eval_opts[0].endswith(model_abs), eval_opts
    assert any(l.startswith("option name Hash type spin default 64 min 1 max 4096") for l in lines)
    assert any(l.startswith("option name Threads type spin default 1 min 1 max 1") for l in lines)
    assert any(l.startswith("option name CounterMove type spin default 1 min 0 max 1") for l in lines)
    for expected in (
        "info string StableRelease NovaZero4_GMStyle",
        "info string StablePhase 15",
        "info string StableModel phase15_e3",
        f"info string ModelSHA256 {EXPECTED_MODEL_SHA}",
    ):
        assert expected in lines, f"missing identity line: {expected}"
    assert not any("experimental/" in l for l in lines), "release handshake references experimental path"
    engine.send("isready")
    ready = engine.read_until(lambda line: line == "readyok")
    assert ready[-1] == "readyok", ready

    engine.send("setoption name Hash value 128")
    engine.send("setoption name CounterMove value 1")
    engine.send("setoption name Threads value 1")
    engine.send("setoption name EvalFile value " + model_abs)
    engine.send("isready")
    ready = engine.read_until(lambda line: line == "readyok")
    assert ready[-1] == "readyok", ready

    engine.send("ucinewgame")
    start_eval = eval_position(engine, None, [])
    nodes500 = bestmove_from(engine, None, [], "nodes 500")
    rc = engine.quit()
    assert rc == 0, f"launcher exit {rc}"
    detail = {
        "handshake_lines": lines,
        "eval_startpos_cp": start_eval,
        "startpos_bestmove_nodes500": nodes500["bestmove"],
        "exit_code": rc,
    }
    _LAST_WRAPPER = detail
    return detail


def _wrapper_probe() -> tuple[int, str]:
    if _LAST_WRAPPER is not None:
        return _LAST_WRAPPER["eval_startpos_cp"], _LAST_WRAPPER["startpos_bestmove_nodes500"]
    wrapper = str(ROOT / "NovaZero4_GMStyle")
    engine = UciEngine([wrapper])
    engine.send("uci")
    engine.read_until(lambda line: line == "uciok")
    ev = eval_position(engine, None, [])
    mv = bestmove_from(engine, None, [], "nodes 500")["bestmove"]
    assert engine.quit() == 0
    return ev, mv


def check_direct_model_loading() -> dict:
    cfg = json.loads((ROOT / "config" / "runtime.json").read_text())
    model_abs = str((ROOT / cfg["model"]).resolve())
    wrapper_eval, wrapper_bestmove = _wrapper_probe()
    env = dict(os.environ)
    env.pop("NZ14_EVALFILE", None)
    env.pop("NZ13_EVALFILE", None)
    env["NZ15_EVALFILE"] = model_abs
    engine = UciEngine([str(ROOT / cfg["engine"])], env=env)
    engine.send("uci")
    lines = engine.read_until(lambda line: line == "uciok")
    assert "id name NovaZero15-Experimental" in lines, lines
    assert "id author NovaZero Phase 15" in lines, lines
    eval_opts = [l for l in lines if l.startswith("option name EvalFile ")]
    assert len(eval_opts) == 1 and eval_opts[0].endswith(model_abs), eval_opts
    direct_eval = eval_position(engine, None, [])
    assert direct_eval == wrapper_eval, (direct_eval, wrapper_eval)
    direct_move = bestmove_from(engine, None, [], "nodes 500")
    assert direct_move["bestmove"] == wrapper_bestmove, (direct_move, wrapper_bestmove)
    rc = engine.quit()
    assert rc == 0, f"direct engine exit {rc}"
    return {
        "direct_uci_id": "NovaZero15-Experimental",
        "direct_eval_startpos_cp": direct_eval,
        "direct_bestmove_nodes500": direct_move["bestmove"],
        "exit_code": rc,
    }


def check_perft() -> dict:
    wrapper = str(ROOT / "NovaZero4_GMStyle")
    engine = UciEngine([wrapper])
    engine.send("uci")
    engine.read_until(lambda line: line == "uciok")

    def perft_for(fen: str | None) -> dict[str, int]:
        if fen:
            engine.send(f"position fen {fen}")
        else:
            engine.send("position startpos")
        counts: dict[str, int] = {}
        for depth in (1, 2, 3):
            engine.send(f"perft {depth}")
            lines = engine.read_until(
                lambda line, d=depth: line.startswith(f"perft {d} ")
            )
            assert lines and lines[-1].startswith(f"perft {depth} "), lines
            counts[str(depth)] = int(lines[-1].split()[2])
        return counts

    start_counts = perft_for(None)
    kp_counts = perft_for("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    rc = engine.quit()
    assert start_counts == {"1": 20, "2": 400, "3": 8902}, start_counts
    assert kp_counts == {"1": 48, "2": 2039, "3": 97862}, kp_counts
    assert rc == 0
    return {"startpos": start_counts, "kiwipete": kp_counts, "exit_code": rc}


def check_eval_search_legal_moves() -> list[dict]:
    wrapper = str(ROOT / "NovaZero4_GMStyle")
    engine = UciEngine([wrapper])
    engine.send("uci")
    engine.read_until(lambda line: line == "uciok")
    cases = [
        ("startpos", None, [], "nodes 500"),
        (
            "italian_opening",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
            [],
            "nodes 800",
        ),
        (
            "mate_in_one",
            "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
            [],
            "nodes 1500",
        ),
        (
            "opening_line",
            None,
            ["e2e4", "e7e5", "g1f3", "b8c6"],
            "nodes 600",
        ),
    ]
    results = []
    for name, fen, moves, go in cases:
        board = chess.Board(fen) if fen else chess.Board()
        for mv in moves:
            board.push_uci(mv)
        ev = eval_position(engine, fen, moves)
        res = bestmove_from(engine, fen, moves, go)
        best = res["bestmove"]
        assert chess.Move.from_uci(best) in board.legal_moves, (name, best)
        results.append(
            {
                "name": name,
                "fen": board.fen(),
                "go": go,
                "eval_cp": ev,
                "bestmove": best,
                "legal": True,
                "search_infos": len(res["infos"]),
                "last_info": res["infos"][-1] if res["infos"] else None,
            }
        )
    rc = engine.quit()
    assert rc == 0
    return results


def play_self_game(opening: list[str], nodes: int, max_plies: int, label: str) -> dict:
    wrapper = str(ROOT / "NovaZero4_GMStyle")
    white = UciEngine([wrapper])
    black = UciEngine([wrapper])
    for eng in (white, black):
        eng.send("uci")
        eng.read_until(lambda line: line == "uciok")
        eng.send("ucinewgame")
        eng.send("isready")
        eng.read_until(lambda line: line == "readyok")
    board = chess.Board()
    moves = list(opening)
    for mv in moves:
        board.push_uci(mv)
    plies = len(moves)
    illegal = 0
    termination = "max_plies"
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        eng = white if board.turn == chess.WHITE else black
        side = "white" if board.turn == chess.WHITE else "black"
        eng.send("position startpos moves " + " ".join(moves))
        eng.send(f"go nodes {nodes}")
        res_lines = eng.read_until(lambda line: line.startswith("bestmove "), timeout=60.0)
        best = None
        for line in res_lines:
            if line.startswith("bestmove "):
                best = line.split()[1]
        assert best is not None and best != "0000", f"{label}: engine returned no move at ply {plies}"
        move = chess.Move.from_uci(best)
        assert move in board.legal_moves, f"{label}: illegal move {best} at ply {plies} ({side})"
        board.push(move)
        moves.append(best)
        plies += 1
    if board.is_game_over(claim_draw=True):
        termination = "game_over"
    rw = white.quit()
    rb = black.quit()
    assert rw == 0 and rb == 0, (label, rw, rb)
    return {
        "label": label,
        "opening": opening,
        "plies": plies,
        "termination": termination,
        "result": board.result(claim_draw=True),
        "legal_moves": plies - len(opening),
        "illegal_moves": illegal,
        "exit_code": 0,
    }


def check_complete_games(games: int) -> dict:
    played = [
        play_self_game([], 200, 160, "selfplay_startpos"),
        play_self_game(
            ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],
            200,
            160,
            "selfplay_italian",
        ),
    ]
    return {"games": played[: max(0, games)]}


def main() -> int:
    guard_no_optimize()
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", help="write JSON verification report to this path")
    parser.add_argument("--games", type=int, default=2)
    args = parser.parse_args()

    check_specs = [
        ("files_and_manifest", check_files_and_manifest),
        ("model_and_runtime_config", check_model_and_runtime_config),
        ("stable_registry", check_stable_registry),
        ("previous_release_preserved", check_previous_release_preserved),
        ("uci_handshake_wrapper", check_uci_handshake_wrapper),
        ("direct_engine_model_loading", check_direct_model_loading),
        ("perft", check_perft),
        ("eval_search_legal_moves", check_eval_search_legal_moves),
        ("complete_games", lambda: check_complete_games(args.games)),
    ]
    checks = []
    for name, fn in check_specs:
        started = time.time()
        try:
            details = fn()
            checks.append({
                "name": name,
                "ok": True,
                "duration_s": round(time.time() - started, 3),
                "details": details,
            })
        except Exception as exc:  # noqa: BLE001
            # Deliberate aggregation catch: any validation exception (assertion failure,
            # missing file, subprocess or parse error) is recorded as a failed check with
            # details preserved, so main() returns a nonzero exit code instead of hiding it.
            checks.append({
                "name": name,
                "ok": False,
                "duration_s": round(time.time() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
            })
    ok = all(c["ok"] for c in checks)
    report = {
        "protocol": "novazero_stable_release_verification_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "release": "NovaZero4_GMStyle",
        "release_dir": "release/NovaZero4_GMStyle",
        "status": "PROMOTION_SUCCESS" if ok else "PROMOTION_FAILED",
        "all_ok": ok,
        "model_sha256": EXPECTED_MODEL_SHA,
        "engine_sha256": EXPECTED_ENGINE_SHA,
        "checks": checks,
        "summary": {c["name"]: c["ok"] for c in checks},
    }
    text = json.dumps(report, indent=1) + "\n"
    if args.report:
        path = Path(args.report)
        if not path.is_absolute():
            path = REPO / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(json.dumps({
        "all_ok": ok,
        "status": report["status"],
        "summary": report["summary"],
    }, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
