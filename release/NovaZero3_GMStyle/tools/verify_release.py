#!/usr/bin/env python3
"""Verify the NovaZero3_GMStyle stable release package and runtime."""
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
import chess.pgn

if not __debug__:
    raise SystemExit(
        "verify_release.py integrity checks rely on assert statements; "
        "run without python -O so failures cannot be stripped"
    )

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
EXPECTED_MODEL_SHA = "bdcf16b4871120e26735792f8f639dc9ad0ea063f0fb2ce67f1c30b589d600f4"
EXPECTED_ENGINE_SHA = "81bd03d61a7316c8518e2c86be3b91097898d1cf38df3803a0a1fb17adb37962"
SOURCE_MODEL = "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13"
SOURCE_MODEL_CARD = "artifacts/phase13/models/exp_hyb_h128/model_card.json"
PREVIOUS_RELEASE = "release/NovaZero2_GMStyle"
PREVIOUS_HASHES = "reports/phase13_stable_promotion/previous_release_hashes.sha256"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class UciEngine:
    def __init__(self, argv: list[str], env: dict[str, str] | None = None) -> None:
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.stderr: list[str] = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr.append(line.rstrip("\n"))

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, predicate, timeout: float = 60.0) -> list[str]:
        collected: list[str] = []
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for engine output; got {collected[-5:]}")
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(f"timed out waiting for engine output; got {collected[-5:]}") from exc
            if line is None:
                raise RuntimeError(f"engine stdout closed; stderr={self.stderr[-5:]}")
            collected.append(line)
            if predicate(line):
                return collected

    def quit(self) -> int:
        try:
            self.send("quit")
        except (BrokenPipeError, ValueError):
            pass
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            return self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
            return -9


def resolve_uci_position(engine: UciEngine, fen: str | None, moves: list[str]) -> None:
    if fen:
        cmd = f"position fen {fen}"
    else:
        cmd = "position startpos"
    if moves:
        cmd += " moves " + " ".join(moves)
    engine.send(cmd)


def bestmove_from(engine: UciEngine, fen: str | None, moves: list[str], go: str) -> dict:
    resolve_uci_position(engine, fen, moves)
    engine.send("go " + go)
    lines = engine.read_until(lambda line: line.startswith("bestmove "), timeout=60.0)
    best = lines[-1].split()[1]
    infos = [line for line in lines if line.startswith("info ")]
    last_info = infos[-1] if infos else ""
    return {
        "bestmove": best,
        "infos": len(infos),
        "last_info": last_info,
        "raw_tail": lines[-3:],
    }


def check_files_and_manifest() -> dict:
    manifest_path = ROOT / "manifest.json"
    assert manifest_path.is_file(), "release manifest.json missing"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["name"] == "NovaZero3_GMStyle"
    assert manifest["release_version"] == "3.0.0"
    assert manifest["status"] == "stable"
    assert manifest["source_phase"] == 13
    assert manifest["source_candidate"] == "exp_hyb_h128"
    assert manifest["model"]["sha256"] == EXPECTED_MODEL_SHA
    assert manifest["model"]["path"] == "weights/nnue_hkp_h128.nz13"
    assert manifest["runtime_config"] == "config/runtime.json"
    assert manifest["previous_release"]["path"] == PREVIOUS_RELEASE
    assert manifest["phase14_experimental_default"] is False
    files = manifest["release_files"]
    assert isinstance(files, dict) and files
    for rel, entry in sorted(files.items()):
        path = ROOT / rel
        assert path.is_file(), f"listed release file missing: {rel}"
        size = path.stat().st_size
        assert size == entry["bytes"], f"size mismatch for {rel}: {size} != {entry['bytes']}"
        digest = sha256_file(path)
        assert digest == entry["sha256"], f"sha256 mismatch for {rel}: {digest} != {entry['sha256']}"
    assert manifest.get("manifest_self_hash_excluded") is True, (
        "manifest must declare manifest_self_hash_excluded: true"
    )
    assert "manifest.json" not in files, "manifest.json must not be listed in its own release_files"
    # The manifest cannot hash itself; it is required on disk and its SHA-256 is
    # recorded in release/stable_release.json and in the verification report.
    listed = set(files) | {"manifest.json"}
    on_disk = {
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file()
    }
    unlisted = sorted(on_disk - listed)
    assert not unlisted, f"unlisted release files: {unlisted}"
    return {
        "manifest_path": str(manifest_path.relative_to(REPO)),
        "manifest_sha256": sha256_file(manifest_path),
        "release_file_count": len(files),
        "manifest_field_checks": "ok",
        "unlisted_files": unlisted,
    }


def check_model_and_config() -> dict:
    cfg = json.loads((ROOT / "config" / "runtime.json").read_text())
    model_path = ROOT / cfg["model"]
    engine_path = ROOT / cfg["engine"]
    assert model_path.is_file()
    assert engine_path.is_file()
    model_sha = sha256_file(model_path)
    engine_sha = sha256_file(engine_path)
    assert model_sha == EXPECTED_MODEL_SHA == cfg["model_sha256"]
    assert engine_sha == EXPECTED_ENGINE_SHA == cfg["engine_sha256"]

    source = REPO / SOURCE_MODEL
    assert source.is_file(), f"source candidate missing: {SOURCE_MODEL}"
    source_sha = sha256_file(source)
    assert source_sha == EXPECTED_MODEL_SHA
    assert source.read_bytes() == model_path.read_bytes(), "release model differs from source candidate"

    card = json.loads((REPO / SOURCE_MODEL_CARD).read_text())
    assert card["variant"] == "exp_hyb_h128"
    assert card["export_sha256"] == EXPECTED_MODEL_SHA
    assert card["in_size"] == 1728 and card["hidden"] == 128 and card["hidden2"] == 32

    raw = model_path.read_bytes()
    assert raw[:8] == b"NZ13HKP1"
    version, in_size, hidden, hidden2, scale = struct.unpack("<4if", raw[8:28])
    expected_bytes = 28 + (in_size * hidden + hidden + hidden2 * hidden + hidden2 + hidden2 + 1) * 4
    assert version == 1
    assert (in_size, hidden, hidden2) == (1728, 128, 32)
    assert abs(scale - 100.0) < 1e-6
    assert len(raw) == expected_bytes, f"model bytes {len(raw)} != expected {expected_bytes}"

    arch = cfg["model_architecture"]
    assert arch["magic"] == "NZ13HKP1"
    assert arch["format_version"] == version
    assert arch["in_size"] == in_size
    assert arch["hidden"] == hidden
    assert arch["hidden2"] == hidden2
    assert abs(arch["out_scale"] - scale) < 1e-6
    assert cfg["default_model"] == cfg["model"]
    assert cfg["source_candidate"] == "exp_hyb_h128"
    assert cfg["phase"] == 13
    assert cfg["phase14_experimental_default"] is False
    assert cfg["env"]["NZ13_EVALFILE"] == cfg["model"]
    assert "phase14" not in cfg["model"].lower()
    assert "phase14" not in cfg["model_source"].lower()
    assert arch["params"] == card["params"]
    assert arch["best_epoch"] == card["best_epoch"]
    assert abs(arch["best_val_mae_cp"] - card["best_val"]["mae_cp"]) < 1e-9

    source_engine = REPO / "experimental/phase13/engine/nz13"
    assert source_engine.is_file()
    assert sha256_file(source_engine) == EXPECTED_ENGINE_SHA
    return {
        "model_path": cfg["model"],
        "model_sha256": model_sha,
        "engine_path": cfg["engine"],
        "engine_sha256": engine_sha,
        "source_candidate": SOURCE_MODEL,
        "source_candidate_sha256": source_sha,
        "model_header": {
            "magic": "NZ13HKP1",
            "version": version,
            "in_size": in_size,
            "hidden": hidden,
            "hidden2": hidden2,
            "out_scale": scale,
            "bytes": len(raw),
        },
        "runtime_config": "config/runtime.json",
    }


def check_registry() -> dict:
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    registry_path = ROOT.parent / "stable_release.json"
    assert registry_path.is_file(), "release/stable_release.json missing"
    reg = json.loads(registry_path.read_text())
    assert reg["status"] == "stable"
    assert reg["official_release"] == "release/NovaZero3_GMStyle"
    assert reg["release_name"] == "NovaZero3_GMStyle"
    assert reg["source_candidate"] == "exp_hyb_h128"
    assert reg["source_phase"] == 13
    assert reg["model"]["path"] == "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"
    assert reg["model"]["sha256"] == EXPECTED_MODEL_SHA
    assert reg["runtime_config"] == "release/NovaZero3_GMStyle/config/runtime.json"
    assert reg["manifest"] == "release/NovaZero3_GMStyle/manifest.json"
    assert reg["manifest_sha256"] == sha256_file(manifest_path)
    assert reg["phase14_experimental_default"] is False
    assert reg["previous_release"]["path"] == PREVIOUS_RELEASE
    assert reg["previous_release"]["status"] == "historical_preserved"
    assert reg["previous_release"]["manifest_sha256"] == manifest["previous_release"]["manifest_sha256"]
    assert reg["previous_release"]["snapshot_sha256"] == manifest["previous_release"]["snapshot_sha256"]
    assert "phase14" not in json.dumps(reg["model"]).lower()
    return {
        "registry_path": "release/stable_release.json",
        "official_release": reg["official_release"],
        "stable_model": reg["model"]["path"],
        "stable_model_sha256": reg["model"]["sha256"],
        "manifest_sha256": reg["manifest_sha256"],
    }


def check_previous_release() -> dict:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    prev_manifest_path = REPO / PREVIOUS_RELEASE / "manifest.json"
    assert prev_manifest_path.is_file()
    prev_manifest_sha = sha256_file(prev_manifest_path)
    assert prev_manifest_sha == manifest["previous_release"]["manifest_sha256"]
    prev_manifest = json.loads(prev_manifest_path.read_text())
    assert prev_manifest["name"] == "NovaZero2_GMStyle"
    assert prev_manifest["phase"] == "Phase 5"
    for rel, entry in prev_manifest["release_files"].items():
        path = REPO / PREVIOUS_RELEASE / rel
        assert path.is_file(), f"previous release file missing: {rel}"
        assert sha256_file(path) == entry["sha256"], f"previous release file changed: {rel}"

    archive = REPO / manifest["previous_release"]["snapshot"]
    assert archive.is_file()
    archive_sha = sha256_file(archive)
    assert archive_sha == manifest["previous_release"]["snapshot_sha256"]
    recorded: dict[str, str] = {}
    for line in (REPO / PREVIOUS_HASHES).read_text().splitlines():
        digest, rel = line.split(None, 1)
        recorded[rel.strip()] = digest
    assert recorded, "previous release hashes record empty"
    seen: dict[str, str] = {}
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if member.isfile():
                f = tf.extractfile(member)
                assert f is not None
                h = hashlib.sha256()
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
                seen[member.name] = h.hexdigest()
    assert seen == recorded, "snapshot archive does not match recorded previous release hashes"
    return {
        "previous_release": PREVIOUS_RELEASE,
        "previous_release_name": prev_manifest["name"],
        "previous_release_phase": prev_manifest["phase"],
        "manifest_sha256": prev_manifest_sha,
        "manifest_listed_files_verified": len(prev_manifest["release_files"]),
        "snapshot": manifest["previous_release"]["snapshot"],
        "snapshot_sha256": archive_sha,
        "snapshot_files_verified": len(seen),
        "byte_for_byte_preserved": True,
    }


def check_uci_handshake() -> dict:
    cfg = json.loads((ROOT / "config" / "runtime.json").read_text())
    model_abs = str((ROOT / cfg["model"]).resolve())
    engine = UciEngine([str(ROOT / cfg["launcher"])])
    engine.send("uci")
    lines = engine.read_until(lambda line: line == "uciok", timeout=20.0)
    assert "id name NovaZero3_GMStyle" in lines, lines
    assert any(line.startswith("id author NovaZero") for line in lines), lines
    for expected in cfg["uci_identity_lines"]:
        assert expected in lines, f"missing identity line: {expected}"
    eval_opt = [line for line in lines if line.startswith("option name EvalFile")]
    assert len(eval_opt) == 1 and eval_opt[0].endswith(model_abs), eval_opt
    engine.send("isready")
    ready = engine.read_until(lambda line: line == "readyok", timeout=10.0)
    assert "readyok" in ready
    engine.send("position startpos")
    engine.send("eval")
    eval_lines = engine.read_until(lambda line: line.startswith("NNUE eval"), timeout=20.0)
    eval_startpos = int(eval_lines[-1].split()[-1])
    rc = engine.quit()
    assert rc == 0, f"launcher exited {rc}; stderr={engine.stderr}"
    return {
        "command": cfg["launcher_command"],
        "handshake_lines": lines,
        "eval_file_default": model_abs,
        "eval_startpos_cp": eval_startpos,
        "exit_code": rc,
    }


def check_direct_model_loading() -> dict:
    cfg = json.loads((ROOT / "config" / "runtime.json").read_text())
    model_abs = str((ROOT / cfg["model"]).resolve())
    env = dict(os.environ)
    env["NZ13_EVALFILE"] = model_abs
    engine = UciEngine([str(ROOT / cfg["engine"])], env=env)
    engine.send("uci")
    lines = engine.read_until(lambda line: line == "uciok", timeout=20.0)
    assert "id name NovaZero13-Experimental" in lines, lines
    assert any(line.startswith("option name EvalFile") and line.endswith(model_abs) for line in lines)
    engine.send("position startpos")
    engine.send("eval")
    ev = engine.read_until(lambda line: line.startswith("NNUE eval"), timeout=20.0)
    eval_startpos = int(ev[-1].split()[-1])
    engine.send("ucinewgame")
    engine.send("position startpos")
    engine.send("go nodes 500")
    search = engine.read_until(lambda line: line.startswith("bestmove "), timeout=60.0)
    best = search[-1].split()[1]
    rc = engine.quit()
    assert rc == 0
    return {
        "direct_command": cfg["direct_engine_command"],
        "eval_file_env": "NZ13_EVALFILE",
        "eval_file_resolved": model_abs,
        "engine_identity": "id name NovaZero13-Experimental",
        "eval_startpos_cp": eval_startpos,
        "startpos_bestmove_nodes500": best,
        "exit_code": rc,
    }


def check_perft() -> dict:
    wrapper = str(ROOT / "NovaZero3_GMStyle")
    engine = UciEngine([wrapper])
    engine.send("uci")
    engine.read_until(lambda line: line == "uciok", timeout=20.0)
    start_counts = {}
    for depth in (1, 2, 3):
        engine.send(f"perft {depth}")
        lines = engine.read_until(lambda line: line.startswith("perft "), timeout=30.0)
        start_counts[depth] = int(lines[-1].split()[-1])
    assert start_counts == {1: 20, 2: 400, 3: 8902}, start_counts
    kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    engine.send(f"position fen {kiwipete}")
    kp_counts = {}
    for depth in (1, 2, 3):
        engine.send(f"perft {depth}")
        lines = engine.read_until(lambda line: line.startswith("perft "), timeout=60.0)
        kp_counts[depth] = int(lines[-1].split()[-1])
    assert kp_counts == {1: 48, 2: 2039, 3: 97862}, kp_counts
    rc = engine.quit()
    assert rc == 0
    return {
        "startpos": {str(k): v for k, v in start_counts.items()},
        "kiwipete": {str(k): v for k, v in kp_counts.items()},
        "expected": {"startpos": {"1": 20, "2": 400, "3": 8902},
                     "kiwipete": {"1": 48, "2": 2039, "3": 97862}},
        "exit_code": rc,
    }


def check_eval_search_and_moves() -> dict:
    wrapper = str(ROOT / "NovaZero3_GMStyle")
    positions = [
        {"name": "startpos", "fen": None, "moves": [], "go": "nodes 500"},
        {"name": "italian_opening", "fen": None,
         "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"], "go": "nodes 800"},
        {"name": "mate_in_one", "fen": "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
         "moves": [], "go": "nodes 1500"},
    ]
    results = []
    for item in positions:
        board = chess.Board(item["fen"]) if item["fen"] else chess.Board()
        for mv in item["moves"]:
            board.push_uci(mv)
        engine = UciEngine([wrapper])
        engine.send("uci")
        engine.read_until(lambda line: line == "uciok", timeout=20.0)
        engine.send("isready")
        engine.read_until(lambda line: line == "readyok", timeout=10.0)
        engine.send("ucinewgame")
        resolve_uci_position(engine, item["fen"], item["moves"])
        engine.send("eval")
        ev = engine.read_until(lambda line: line.startswith("NNUE eval"), timeout=20.0)
        eval_cp = int(ev[-1].split()[-1])
        result = bestmove_from(engine, item["fen"], item["moves"], item["go"])
        rc = engine.quit()
        assert rc == 0, f"{item['name']}: launcher exit {rc}"
        assert result["bestmove"] != "0000", f"{item['name']}: no legal move returned"
        move = chess.Move.from_uci(result["bestmove"])
        assert move in board.legal_moves, f"{item['name']}: illegal move {result['bestmove']}"
        assert result["infos"] > 0, f"{item['name']}: no search info"
        results.append({
            "name": item["name"],
            "fen": board.fen(),
            "go": item["go"],
            "eval_cp": eval_cp,
            "bestmove": result["bestmove"],
            "legal": True,
            "search_infos": result["infos"],
            "last_info": result["last_info"],
            "exit_code": rc,
        })
    assert results[2]["bestmove"] == "e1e8", f"mate-in-one move mismatch: {results[2]}"
    return {"positions": results}


def play_self_game(wrapper: str, opening: list[str], nodes: int, max_plies: int, label: str) -> dict:
    board = chess.Board()
    for mv in opening:
        board.push_uci(mv)
    engine = UciEngine([wrapper])
    engine.send("uci")
    engine.read_until(lambda line: line == "uciok", timeout=20.0)
    engine.send("isready")
    engine.read_until(lambda line: line == "readyok", timeout=10.0)
    engine.send("ucinewgame")
    moves = list(opening)
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        side = board.turn
        engine.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        engine.send(f"go nodes {nodes}")
        lines = engine.read_until(lambda line: line.startswith("bestmove "), timeout=60.0)
        best = lines[-1].split()[1]
        assert best != "0000", f"{label}: engine returned no move at ply {plies}"
        move = chess.Move.from_uci(best)
        assert move in board.legal_moves, f"{label}: illegal move {best} at ply {plies} ({side})"
        board.push(move)
        moves.append(best)
        plies += 1
    rc = engine.quit()
    assert rc == 0, f"{label}: launcher exit {rc}"
    over = board.is_game_over(claim_draw=True)
    if over:
        result = board.result(claim_draw=True)
        termination = "game_over"
    else:
        result = "1/2-1/2"
        termination = f"move_limit_{max_plies}"
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = f"NovaZero3_GMStyle self-play verification ({label})"
    game.headers["White"] = "NovaZero3_GMStyle"
    game.headers["Black"] = "NovaZero3_GMStyle"
    game.headers["Result"] = result
    return {
        "label": label,
        "opening": opening,
        "plies": plies,
        "termination": termination,
        "fen": board.fen(),
        "result": result,
        "illegal_moves": 0,
        "exit_code": rc,
        "pgn": str(game),
    }


def check_complete_games(games: int = 2, nodes: int = 400, max_plies: int = 200) -> dict:
    wrapper = str(ROOT / "NovaZero3_GMStyle")
    specs = [
        ("selfplay_startpos", []),
        ("selfplay_italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]),
    ][:games]
    played = [play_self_game(wrapper, opening, nodes, max_plies, label) for label, opening in specs]
    assert len(played) == games
    assert all(g["termination"] == "game_over" for g in played), played
    return {
        "games_played": len(played),
        "nodes_per_move": nodes,
        "max_plies": max_plies,
        "games": played,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", help="write JSON verification report to this path")
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--nodes", type=int, default=400)
    parser.add_argument("--max-plies", type=int, default=200)
    args = parser.parse_args()

    check_specs = [
        ("files_and_manifest", check_files_and_manifest),
        ("model_and_runtime_config", check_model_and_config),
        ("stable_registry", check_registry),
        ("previous_release_preserved", check_previous_release),
        ("uci_handshake_wrapper", check_uci_handshake),
        ("direct_engine_model_loading", check_direct_model_loading),
        ("perft", check_perft),
        ("eval_search_legal_moves", check_eval_search_and_moves),
        ("complete_games", lambda: check_complete_games(args.games, args.nodes, args.max_plies)),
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
        "release": "NovaZero3_GMStyle",
        "release_dir": "release/NovaZero3_GMStyle",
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
