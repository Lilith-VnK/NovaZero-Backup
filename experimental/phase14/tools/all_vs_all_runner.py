#!/usr/bin/env python3
"""Phase 14 all-vs-all round-robin tournament runner.

Plays every registered Phase 14 model against every other model through the
nz14 UCI engine under identical 10+0 search conditions, emits a persisted
versioned event stream for the live arena, persists every game atomically,
supports pause/resume/stop and interruption recovery, and applies the
pre-registered adaptive extension rule for close pairings.

Usage:
  python3 experimental/phase14/tools/all_vs_all_runner.py \
      --config artifacts/phase14/all_vs_all/configs/tournament_config.yaml
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import chess
import chess.pgn
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tournament_stats as ts  # noqa: E402
from all_vs_all_prepare import game_specs_for_pairing, sha256_file  # noqa: E402

PROTOCOL_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_result_white_score(result) -> float | None:
    """Parse a PGN result score pair (e.g. a win for white, draw) into white's score."""
    if not isinstance(result, str):
        return None
    parts = result.split("-")
    if len(parts) != 2 or not all(re.fullmatch(r"\d+(?:/\d+)?", p) for p in parts):
        return None
    left, right = Fraction(parts[0]), Fraction(parts[1])
    if left + right != 1:
        return None
    return float(left)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1) + "\n")


def append_jsonl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, separators=(",", ":")) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class EventBus:
    """Append-only, thread-safe, monotonically sequenced JSONL event log."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.seq = self._recover()
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)

    def _recover(self) -> int:
        if not self.path.exists():
            return 0
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            idx = data.rfind(b"\n")
            good = data[: idx + 1] if idx >= 0 else b""
            self.path.write_bytes(good)
            data = good
        last = 0
        for line in data.splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
                if isinstance(ev, dict) and isinstance(ev.get("seq"), int):
                    last = max(last, ev["seq"])
            except Exception:
                continue
        return last

    def emit(self, etype: str, data: dict, fsync: bool = False) -> dict:
        with self.lock:
            self.seq += 1
            ev = {
                "v": PROTOCOL_VERSION,
                "seq": self.seq,
                "ts": utc_now(),
                "type": etype,
                "data": data,
            }
            self.fh.write(json.dumps(ev, separators=(",", ":")) + "\n")
            self.fh.flush()
            if fsync:
                os.fsync(self.fh.fileno())
            return ev

    def close(self) -> None:
        with self.lock:
            self.fh.flush()
            self.fh.close()


class EngineError(RuntimeError):
    pass


class EngineIdentityError(EngineError):
    pass


class UciEngine:
    def __init__(self, binary: Path):
        self.binary = binary
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.q: queue.Queue = queue.Queue()
        self.reader = threading.Thread(target=self._reader, daemon=True)
        self.reader.start()
        self.identity_cp = None
        self.engine_name = None

    def _reader(self) -> None:
        try:
            for line in self.proc.stdout:
                self.q.put(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            self.q.put(None)

    def send(self, cmd: str) -> None:
        if self.proc.poll() is not None:
            raise EngineError(f"engine exited with code {self.proc.returncode}")
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except Exception as exc:
            raise EngineError(f"write failed: {exc}")

    def _get(self, timeout: float):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return "__TIMEOUT__"

    def wait_for(self, predicate, timeout: float, what: str) -> str:
        deadline = time.monotonic() + timeout
        while True:
            line = self._get(min(0.1, max(0.001, deadline - time.monotonic())))
            if line == "__TIMEOUT__":
                if time.monotonic() >= deadline:
                    raise EngineError(f"timeout waiting for {what}")
                continue
            if line is None:
                raise EngineError(f"engine closed stdout while waiting for {what}")
            if predicate(line):
                return line

    def init(self, eval_file: Path, hash_mb: int, threads: int,
             verify_fen: str, expected_cp: int, tolerance_cp: int) -> int:
        self.send("uci")
        line = self.wait_for(lambda l: l == "uciok", 10.0, "uciok")
        _ = line
        self.send(f"setoption name Hash value {int(hash_mb)}")
        self.send(f"setoption name Threads value {int(threads)}")
        self.send(f"setoption name EvalFile value {eval_file.resolve()}")
        self.send("isready")
        self.wait_for(lambda l: l == "readyok", 60.0, "readyok")
        self.send(f"position fen {verify_fen}")
        self.send("eval")
        line = self.wait_for(lambda l: l.startswith("NNUE eval "), 10.0, "NNUE eval")
        try:
            cp = int(line.split()[2])
        except Exception as exc:
            raise EngineError(f"bad eval line: {line!r}: {exc}")
        self.identity_cp = cp
        if expected_cp is None or abs(cp - int(expected_cp)) > int(tolerance_cp):
            raise EngineIdentityError(
                f"identity mismatch: engine={cp} expected={expected_cp} tol={tolerance_cp}"
            )
        return cp

    def go(self, pos_cmd: str, clocks: dict, soft_ms: int, abort_event: threading.Event,
           hard_grace_ms: int = 5000) -> dict:
        self.send(pos_cmd)
        t0 = time.monotonic()
        self.send(
            f"go wtime {int(clocks['white'])} btime {int(clocks['black'])} winc 0 binc 0"
        )
        info: dict = {}
        stopped = False
        soft_deadline = t0 + soft_ms / 1000.0
        hard_deadline = soft_deadline + hard_grace_ms / 1000.0
        while True:
            if abort_event.is_set():
                try:
                    self.send("stop")
                except EngineError:
                    pass
                # Drain until bestmove or a short grace period so the engine is idle.
                drain_end = time.monotonic() + 1.0
                while time.monotonic() < drain_end:
                    line = self._get(0.05)
                    if line == "__TIMEOUT__":
                        if self.proc.poll() is not None:
                            break
                        continue
                    if line is None or (isinstance(line, str) and line.startswith("bestmove")):
                        break
                return {"aborted": True, "elapsed_ms": round((time.monotonic() - t0) * 1000)}
            now = time.monotonic()
            if not stopped and now >= soft_deadline:
                self.send("stop")
                stopped = True
            if now >= hard_deadline:
                raise EngineError("engine did not return bestmove after stop")
            line = self._get(0.02)
            if line == "__TIMEOUT__":
                continue
            if line is None:
                raise EngineError("engine exited during search")
            if line.startswith("info "):
                _parse_info(line, info)
            elif line.startswith("bestmove "):
                elapsed_ms = round((time.monotonic() - t0) * 1000)
                parts = line.split()
                best = parts[1] if len(parts) > 1 else "0000"
                return {
                    "bestmove": best,
                    "elapsed_ms": elapsed_ms,
                    "info": info,
                    "stopped_at_soft": stopped,
                }

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=1.0)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=1.0)
            except Exception:
                pass


def _parse_info(line: str, info: dict) -> None:
    toks = line.split()
    i = 1
    while i < len(toks):
        t = toks[i]
        if t == "depth" and i + 1 < len(toks):
            try:
                info["depth"] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif t == "seldepth" and i + 1 < len(toks):
            try:
                info["seldepth"] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif t == "nodes" and i + 1 < len(toks):
            try:
                info["nodes"] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif t == "nps" and i + 1 < len(toks):
            try:
                info["nps"] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif t == "time" and i + 1 < len(toks):
            try:
                info["time"] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif t == "score" and i + 2 < len(toks):
            kind = toks[i + 1]
            if kind in ("cp", "mate"):
                try:
                    info["score_type"] = kind
                    info["score_value"] = int(toks[i + 2])
                except ValueError:
                    pass
            i += 3
        elif t == "pv":
            info["pv"] = " ".join(toks[i + 1:])
            break
        else:
            i += 1


def opening_entries_for(opening: dict) -> list[dict]:
    board = chess.Board()
    entries = []
    for uci in opening["moves"]:
        mv = chess.Move.from_uci(uci)
        if mv not in board.legal_moves:
            raise EngineError(f"illegal opening move {uci} in opening {opening.get('name')}")
        san = board.san(mv)
        color = "white" if board.turn == chess.WHITE else "black"
        board.push(mv)
        entries.append({
            "ply": len(entries) + 1,
            "color": color,
            "uci": uci,
            "san": san,
            "fen": board.fen(),
            "from": uci[0:2],
            "to": uci[2:4],
        })
    return entries


def build_pgn(spec: dict, opening: dict, opening_entries: list[dict], moves: list[dict],
              result: str, termination: str) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "NovaZero Phase 14 All-vs-All Round-Robin"
    game.headers["Site"] = "NovaZero Local Arena"
    game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    game.headers["Round"] = f"{spec['pairing_id']}-{spec['game_id'].split('__')[-1]}"
    game.headers["White"] = spec["white"]
    game.headers["Black"] = spec["black"]
    game.headers["Result"] = result
    game.headers["Tournament"] = "phase14_all_vs_all"
    game.headers["Pairing"] = spec["pairing_id"]
    game.headers["GameId"] = spec["game_id"]
    game.headers["OpeningIndex"] = str(spec["opening_idx"])
    game.headers["Opening"] = opening["name"]
    game.headers["Termination"] = termination
    node = game
    for e in opening_entries:
        node = node.add_variation(chess.Move.from_uci(e["uci"]))
    for m in moves:
        node = node.add_variation(chess.Move.from_uci(m["uci"]))
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter) + "\n"


def play_game(spec: dict, ctx: dict) -> dict:
    """Play one game between two nz14 engines. Returns record / aborted / failed."""
    bus: EventBus = ctx["bus"]
    abort_event: threading.Event = ctx["abort_event"]
    cfg = ctx["config"]
    models = ctx["models"]
    openings = ctx["openings"]
    paths = ctx["paths"]
    tc = cfg["time_control"]
    eng_cfg = cfg["engine"]
    iv = eng_cfg["identity_verification"]
    data_dir = paths["data_dir"]
    game_id = spec["game_id"]
    pairing_id = spec["pairing_id"]

    opening = openings[spec["opening_idx"]]
    opening_entries = opening_entries_for(opening)
    board = chess.Board()
    for e in opening_entries:
        board.push(chess.Move.from_uci(e["uci"]))
    opening_plies = len(opening_entries)
    initial_ms = int(tc["initial_ms"])
    clocks = {"white": initial_ms, "black": initial_ms}
    started_utc = utc_now()
    t_start = time.monotonic()

    bus.emit("game_started", {
        "game_id": game_id,
        "pairing_id": pairing_id,
        "pairing_dir": spec["pairing_dir"],
        "model_a": spec["model_a"],
        "model_b": spec["model_b"],
        "white": spec["white"],
        "black": spec["black"],
        "white_is_a": spec["white_is_a"],
        "color_tag": spec["color_tag"],
        "game_number": 2 * spec["opening_idx"] + (1 if spec["color_tag"] == "wA" else 2) + 1,
        "opening_idx": spec["opening_idx"],
        "opening_name": opening["name"],
        "opening_family": opening["family"],
        "opening_source": opening.get("source", ""),
        "opening_moves": opening_entries,
        "position_fen": board.fen(),
        "clocks": {"white_clock_ms": clocks["white"], "black_clock_ms": clocks["black"]},
        "time_control": {
            "label": tc["label"], "initial_ms": initial_ms, "increment_ms": tc["increment_ms"],
            "soft_fraction": tc["soft_fraction"], "soft_min_ms": tc["soft_min_ms"],
            "max_plies": tc["max_plies"],
        },
        "started_utc": started_utc,
    })
    bus.emit("position_updated", {
        "game_id": game_id,
        "pairing_id": pairing_id,
        "fen": board.fen(),
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "ply": opening_plies,
        "last_move": (
            {"uci": opening_entries[-1]["uci"], "san": opening_entries[-1]["san"],
             "from": opening_entries[-1]["from"], "to": opening_entries[-1]["to"],
             "color": opening_entries[-1]["color"]}
            if opening_entries else None
        ),
        "white_clock_ms": clocks["white"],
        "black_clock_ms": clocks["black"],
        "check": board.is_check(),
        "checkmate": board.is_checkmate(),
        "moves_san": [e["san"] for e in opening_entries],
    })

    engines: dict[str, UciEngine] = {}
    identity: dict = {}
    try:
        for color in ("white", "black"):
            mid = spec[color]
            m = models[mid]
            eng = UciEngine(ctx["engine_binary"])
            engines[color] = eng
            cp = eng.init(
                (ROOT / m["nnue_path"]),
                int(eng_cfg["uci_options"].get("Hash", 64)),
                int(eng_cfg["uci_options"].get("Threads", 1)),
                iv["fen"],
                m.get("expected_eval_cp"),
                int(iv.get("tolerance_cp", 1)),
            )
            identity[f"{color}_eval_cp_engine"] = cp
            identity[f"{color}_eval_cp_expected"] = m.get("expected_eval_cp")
            identity[f"{color}_model_sha256"] = m["sha256"]
            identity[f"{color}_engine"] = str(eng_cfg["binary"])
            identity[f"{color}_engine_sha256"] = ctx["engine_sha256"]
    except Exception as exc:
        for eng in engines.values():
            eng.close()
        reason = f"engine load/identity failure: {exc}"
        bad_model = spec["white"] if "white" in str(exc) else None
        bus.emit("model_failed", {
            "game_id": game_id, "pairing_id": pairing_id,
            "model_id": bad_model or spec["white"],
            "reason": reason, "fatal": True,
        })
        return {"status": "failed", "game_id": game_id, "pairing_id": pairing_id,
                "reason": reason, "started_utc": started_utc}

    played: list[dict] = []
    all_uci: list[str] = [e["uci"] for e in opening_entries]
    think = {"white": 0.0, "black": 0.0}
    move_counts = {"white": 0, "black": 0}
    nodes_sum = {"white": 0.0, "black": 0.0}
    nodes_move_counts = {"white": 0, "black": 0}
    result = None
    termination = None
    winner = None
    illegal_by = None
    crash_by = None
    time_forfeit_by = None
    failed_model_id = None

    try:
        while True:
            if abort_event.is_set():
                for eng in engines.values():
                    eng.close()
                return {"status": "aborted", "game_id": game_id, "pairing_id": pairing_id,
                        "ply": opening_plies + len(played), "started_utc": started_utc}
            outcome = board.outcome(claim_draw=False)
            if outcome is not None:
                result = board.result(claim_draw=False)
                termination = outcome.termination.name.lower()
                winner = {chess.WHITE: "white", chess.BLACK: "black"}.get(outcome.winner)
                break
            if opening_plies + len(played) >= int(tc["max_plies"]):
                result = "1/2-1/2"
                termination = "max_plies_adjudication"
                winner = None
                break
            color = "white" if board.turn == chess.WHITE else "black"
            other = "black" if color == "white" else "white"
            mover_model = spec[color]
            eng = engines[color]
            remaining = clocks[color]
            soft = max(int(tc["soft_min_ms"]), int(remaining * float(tc["soft_fraction"])))
            pos_cmd = (
                "position startpos moves " + " ".join(all_uci)
                if all_uci else "position startpos"
            )
            try:
                go_res = eng.go(pos_cmd, clocks, soft, abort_event)
            except EngineError as exc:
                crash_by = mover_model
                failed_model_id = mover_model
                termination = "engine_crash"
                result = "0-1" if color == "white" else "1-0"
                winner = other
                bus.emit("model_failed", {
                    "game_id": game_id, "pairing_id": pairing_id,
                    "model_id": mover_model, "reason": f"engine error during search: {exc}",
                    "fatal": False,
                })
                break
            if go_res.get("aborted"):
                for e in engines.values():
                    e.close()
                return {"status": "aborted", "game_id": game_id, "pairing_id": pairing_id,
                        "ply": opening_plies + len(played), "started_utc": started_utc}
            elapsed = int(go_res["elapsed_ms"])
            clocks[color] -= elapsed
            bm = go_res.get("bestmove", "0000")
            info = go_res.get("info", {})
            mv = None
            try:
                mv = chess.Move.from_uci(bm)
            except Exception:
                mv = None
            if mv is None or mv not in board.legal_moves:
                illegal_by = mover_model
                failed_model_id = mover_model
                termination = "illegal_move"
                result = "0-1" if color == "white" else "1-0"
                winner = other
                bus.emit("model_failed", {
                    "game_id": game_id, "pairing_id": pairing_id,
                    "model_id": mover_model, "reason": f"illegal or missing move {bm!r}",
                    "fatal": False,
                })
                break
            if clocks[color] <= 0:
                time_forfeit_by = mover_model
                termination = "time_forfeit"
                result = "0-1" if color == "white" else "1-0"
                winner = other
                break
            san = board.san(mv)
            board.push(mv)
            all_uci.append(bm)
            ply = opening_plies + len(played) + 1
            move_rec = {
                "ply": ply,
                "move_number": (ply + 1) // 2,
                "color": color,
                "uci": bm,
                "san": san,
                "from": bm[0:2],
                "to": bm[2:4],
                "fen": board.fen(),
                "elapsed_ms": elapsed,
                "soft_budget_ms": soft,
                "white_clock_ms": clocks["white"],
                "black_clock_ms": clocks["black"],
                "nodes": info.get("nodes"),
                "depth": info.get("depth"),
                "seldepth": info.get("seldepth"),
                "nps": info.get("nps"),
                "engine_time_ms": info.get("time"),
                "score": (
                    {"type": info["score_type"], "value": info["score_value"]}
                    if "score_type" in info else None
                ),
                "check": board.is_check(),
                "checkmate": board.is_checkmate(),
                "stopped_at_soft": bool(go_res.get("stopped_at_soft")),
            }
            played.append(move_rec)
            think[color] += elapsed
            move_counts[color] += 1
            if info.get("nodes") is not None:
                nodes_sum[color] += int(info["nodes"])
                nodes_move_counts[color] += 1
            bus.emit("move_played", {
                "game_id": game_id,
                "pairing_id": pairing_id,
                "ply": ply,
                "move_number": move_rec["move_number"],
                "color": color,
                "mover": mover_model,
                "uci": bm,
                "san": san,
                "last_move": {"uci": bm, "san": san, "from": bm[0:2], "to": bm[2:4],
                              "color": color},
                "fen": board.fen(),
                "clocks": {"white_clock_ms": clocks["white"],
                           "black_clock_ms": clocks["black"]},
                "elapsed_ms": elapsed,
                "soft_budget_ms": soft,
                "nodes": info.get("nodes"),
                "depth": info.get("depth"),
                "seldepth": info.get("seldepth"),
                "nps": info.get("nps"),
                "score": move_rec["score"],
                "check": board.is_check(),
                "checkmate": board.is_checkmate(),
            })
            bus.emit("clock_updated", {
                "game_id": game_id,
                "pairing_id": pairing_id,
                "white_clock_ms": clocks["white"],
                "black_clock_ms": clocks["black"],
                "side_to_move": "black" if color == "white" else "white",
                "mover": color,
                "elapsed_ms": elapsed,
                "ply": ply,
            })
    finally:
        for eng in engines.values():
            eng.close()

    finished_utc = utc_now()
    duration_s = round(time.monotonic() - t_start, 3)
    white_score = parse_result_white_score(result)
    if white_score is None:
        white_score = 0.5
    score_a = white_score if spec["white_is_a"] else 1.0 - white_score
    summary = {
        "white_think_ms": round(think["white"], 1),
        "black_think_ms": round(think["black"], 1),
        "white_move_count": move_counts["white"],
        "black_move_count": move_counts["black"],
        "white_avg_move_ms": round(think["white"] / move_counts["white"], 2) if move_counts["white"] else 0.0,
        "black_avg_move_ms": round(think["black"] / move_counts["black"], 2) if move_counts["black"] else 0.0,
        "white_nodes": int(nodes_sum["white"]),
        "black_nodes": int(nodes_sum["black"]),
        "white_nodes_move_count": nodes_move_counts["white"],
        "black_nodes_move_count": nodes_move_counts["black"],
        "white_avg_nodes": round(nodes_sum["white"] / nodes_move_counts["white"], 1) if nodes_move_counts["white"] else 0.0,
        "black_avg_nodes": round(nodes_sum["black"] / nodes_move_counts["black"], 1) if nodes_move_counts["black"] else 0.0,
    }
    pgn_text = "" if result is None else build_pgn(
        spec, opening, opening_entries, played, result, termination or "unknown"
    )
    game_rel = f"games/{spec['pairing_dir']}/{game_id}.json"
    pgn_rel = f"pgn/{spec['pairing_dir']}/{game_id}.pgn"
    record = {
        "schema_version": 1,
        "game_id": game_id,
        "pairing_id": pairing_id,
        "pairing_dir": spec["pairing_dir"],
        "model_a": spec["model_a"],
        "model_b": spec["model_b"],
        "white": spec["white"],
        "black": spec["black"],
        "white_is_a": spec["white_is_a"],
        "color_tag": spec["color_tag"],
        "opening_idx": spec["opening_idx"],
        "opening_name": opening["name"],
        "opening_family": opening["family"],
        "opening_source": opening.get("source", ""),
        "opening_uci": [e["uci"] for e in opening_entries],
        "opening_san": [e["san"] for e in opening_entries],
        "opening_entries": opening_entries,
        "initial_fen": chess.STARTING_FEN,
        "result": result,
        "score_a": score_a,
        "termination": termination,
        "winner": winner,
        "plies": opening_plies + len(played),
        "engine_plies": len(played),
        "fen_final": board.fen(),
        "moves": played,
        "summary": summary,
        "illegal_by": illegal_by,
        "crash_by": crash_by,
        "time_forfeit_by": time_forfeit_by,
        "failed_model_id": failed_model_id,
        "duration_s": duration_s,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "config_sha256": ctx["config_sha256"],
        "engine": {
            "binary": str(eng_cfg["binary"]),
            "binary_sha256": ctx["engine_sha256"],
            "uci_options": eng_cfg["uci_options"],
            "identity_verification": iv,
        },
        "identity": identity,
        "time_control": tc,
        "game_path": game_rel,
        "pgn_path": pgn_rel,
        "pgn": pgn_text,
    }
    atomic_write_json(data_dir / game_rel, record)
    atomic_write_text(data_dir / pgn_rel, pgn_text)
    return {"status": "completed", "record": record}


def compact_summary(record: dict) -> dict:
    keys = (
        "game_id", "pairing_id", "pairing_dir", "model_a", "model_b", "white", "black",
        "white_is_a", "color_tag", "opening_idx", "opening_name", "opening_family",
        "result", "score_a", "termination", "winner", "plies", "engine_plies",
        "duration_s", "summary", "illegal_by", "crash_by", "time_forfeit_by",
        "failed_model_id", "started_utc", "finished_utc", "pgn_path", "game_path",
    )
    out = {k: record.get(k) for k in keys}
    return out


def validate_record(record: dict, spec: dict, config: dict, openings: list[dict],
                    config_sha: str | None) -> list[str]:
    errors = []
    if config_sha is not None and record.get("config_sha256") != config_sha:
        errors.append("config_sha256 mismatch")
    for key in ("game_id", "pairing_id", "white", "black", "model_a", "model_b",
                "opening_idx", "color_tag", "white_is_a"):
        if record.get(key) != spec[key]:
            errors.append(f"{key} mismatch: {record.get(key)!r} != {spec[key]!r}")
    opening = openings[spec["opening_idx"]]
    board = chess.Board()
    opening_ucis = list(opening["moves"])
    moves = record.get("moves") or []
    try:
        ucis = opening_ucis + [m["uci"] for m in moves]
        for i, uci in enumerate(ucis):
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                errors.append(f"illegal move at ply {i + 1}: {uci}")
                break
            board.push(mv)
            if i >= len(opening_ucis):
                m = moves[i - len(opening_ucis)]
                if m.get("fen") != board.fen():
                    errors.append(f"fen mismatch at ply {i + 1}")
    except Exception as exc:
        errors.append(f"replay error: {exc}")
    if record.get("fen_final") != board.fen():
        errors.append("final fen mismatch")
    res = record.get("result")
    term = record.get("termination")
    white_score = parse_result_white_score(res)
    forfeit_terms = {"engine_crash", "illegal_move", "time_forfeit"}
    if term in forfeit_terms:
        if white_score is None or white_score == 0.5:
            errors.append("forfeit without decisive result")
    else:
        outcome = board.outcome(claim_draw=False)
        if outcome is not None:
            if term != outcome.termination.name.lower():
                errors.append(f"termination mismatch: {term} != {outcome.termination.name.lower()}")
            if res != board.result(claim_draw=False):
                errors.append("result mismatch with board outcome")
        elif term == "max_plies_adjudication":
            if white_score != 0.5:
                errors.append("adjudicated draw result mismatch")
        else:
            errors.append(f"non-terminal position with termination={term}")
    if record.get("plies") != len(ucis):
        errors.append("plies mismatch")
    white_is_a = spec["white_is_a"]
    if white_score is None:
        errors.append(f"unparseable result {res!r}")
        expected_score_a = None
    else:
        expected_score_a = white_score if white_is_a else 1.0 - white_score
    if expected_score_a is not None and abs(float(record.get("score_a", -99)) - expected_score_a) > 1e-9:
        errors.append("score_a mismatch")
    ident = record.get("identity") or {}
    for color in ("white", "black"):
        if f"{color}_eval_cp_engine" not in ident:
            errors.append(f"missing engine identity probe for {color}")
    return errors


def pgn_matches_record(pgn_text: str, record: dict) -> bool:
    import io as _io
    try:
        pg = chess.pgn.read_game(_io.StringIO(pgn_text))
        if pg is None:
            return False
        ucis = [m.uci() for m in pg.mainline_moves()]
        expect = [e["uci"] for e in record.get("opening_entries", [])] + [
            m["uci"] for m in record.get("moves", [])
        ]
        return ucis == expect and pg.headers.get("Result") == record.get("result")
    except Exception:
        return False


def effective_openings_count(config: dict, openings: list[dict]) -> int:
    by_pairing = config["openings"].get("base_opening_indices_by_pairing")
    if not by_pairing:
        return len(openings)
    used = set(config["openings"]["extension_opening_indices"])
    for idx_list in by_pairing.values():
        used.update(idx_list)
    return len(used)


def load_and_validate(data_dir: Path, config: dict, openings: list[dict],
                      config_sha: str | None) -> dict:
    base_idx = config["openings"]["base_opening_indices"]
    ext_idx = config["openings"]["extension_opening_indices"]
    by_pairing_idx = config["openings"].get("base_opening_indices_by_pairing") or {}
    base_specs: dict[str, list[dict]] = {}
    ext_specs: dict[str, list[dict]] = {}
    specs: dict[str, dict] = {}
    for p in config["pairings"]:
        b = game_specs_for_pairing(p, openings, by_pairing_idx.get(p["pairing_id"], base_idx))
        e = game_specs_for_pairing(p, openings, ext_idx)
        base_specs[p["pairing_id"]] = b
        ext_specs[p["pairing_id"]] = e
        for s in b + e:
            specs[s["game_id"]] = s
    completed: dict[str, dict] = {}
    corrupt: list[dict] = []
    duplicates: list[str] = []
    pgn_regenerated = 0
    gdir = data_dir / "games"
    if gdir.exists():
        for f in sorted(gdir.rglob("*.json")):
            try:
                rec = json.loads(f.read_text())
            except Exception as exc:
                corrupt.append({"path": str(f.relative_to(data_dir)), "errors": [f"json: {exc}"]})
                continue
            gid = rec.get("game_id") or f.stem
            if gid != f.stem:
                corrupt.append({"path": str(f.relative_to(data_dir)), "errors": ["filename/game_id mismatch"]})
                continue
            spec = specs.get(gid)
            if spec is None:
                corrupt.append({"path": str(f.relative_to(data_dir)), "game_id": gid,
                                "errors": ["unknown game_id for this configuration"]})
                continue
            if gid in completed:
                duplicates.append(gid)
                continue
            errs = validate_record(rec, spec, config, openings, config_sha)
            if errs:
                corrupt.append({"path": str(f.relative_to(data_dir)), "game_id": gid, "errors": errs})
                try:
                    shutil.copyfile(f, f.with_name(f.name + ".corrupt"))
                except Exception:
                    pass
                continue
            pgn_path = data_dir / rec.get("pgn_path", "")
            regen = not pgn_path.exists() or not rec.get("pgn_path")
            if not regen:
                regen = not pgn_matches_record(pgn_path.read_text(errors="replace"), rec)
            if regen:
                text = rec.get("pgn") or build_pgn(
                    spec, openings[spec["opening_idx"]], rec.get("opening_entries", []),
                    rec.get("moves", []), rec["result"], rec.get("termination", "unknown"),
                )
                atomic_write_text(pgn_path, text)
                pgn_regenerated += 1
            completed[gid] = compact_summary(rec)
    return {
        "specs": specs, "base_specs": base_specs, "ext_specs": ext_specs,
        "completed": completed, "corrupt": corrupt, "duplicates": duplicates,
        "pgn_regenerated": pgn_regenerated,
    }


def detect_incomplete_from_events(events_path: Path, completed: dict) -> list[dict]:
    if not events_path.exists():
        return []
    started: dict[str, dict] = {}
    finished: set[str] = set()
    for line in events_path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        t = ev.get("type")
        d = ev.get("data") or {}
        gid = d.get("game_id")
        if not gid:
            continue
        if t == "game_started":
            started[gid] = {"detected_utc": utc_now(), "game_id": gid,
                            "pairing_id": d.get("pairing_id"), "started_utc": ev.get("ts"),
                            "reason": "started_without_finished_event", "action": "not_counted"}
        elif t in ("game_finished", "game_aborted", "game_failed"):
            finished.add(gid)
    return [v for gid, v in started.items() if gid not in finished and gid not in completed]


def compute_live_statistics(completed: dict, config: dict, model_meta: dict,
                            openings_count: int, provisional: bool) -> dict:
    model_ids = [m["model_id"] for m in config["models"]]
    games = list(completed.values())
    stats_cfg = config["statistics"]
    alpha = float(stats_cfg["alpha"])
    seed = int(stats_cfg["bootstrap_seed"])
    resamples = int(stats_cfg["bootstrap_resamples_live"] if provisional
                    else stats_cfg["bootstrap_resamples_pairwise"])
    bt_resamples = int(stats_cfg["bootstrap_resamples_live"] if provisional
                       else stats_cfg["bootstrap_resamples_bradley_terry"])
    overall = ts.overall_model_stats(games, model_ids)
    bt = ts.bradley_terry_ratings(games, model_ids, openings=openings_count)
    boot = ts.bootstrap_bradley_terry(games, model_ids, resamples=bt_resamples, seed=seed,
                                      openings=openings_count, alpha=alpha)
    tables = ts.build_pairwise_tables(games, model_ids, resamples=resamples, seed=seed,
                                      alpha=alpha, openings=openings_count)
    leaderboard = []
    for mid in model_ids:
        leaderboard.append({
            "model_id": mid,
            "eligibility": model_meta[mid]["eligibility"],
            "arch": model_meta[mid]["arch"],
            "games": overall[mid]["games"],
            "wins": overall[mid]["wins"],
            "draws": overall[mid]["draws"],
            "losses": overall[mid]["losses"],
            "points": overall[mid]["points"],
            "score_pct": overall[mid]["score_pct"],
            "elo": bt["ratings"][mid],
            "elo_ci95_low": boot["ci95"][mid][0],
            "elo_ci95_high": boot["ci95"][mid][1],
            "bounded_low": mid in bt["bounded_low"],
            "bounded_high": mid in bt["bounded_high"],
        })
    leaderboard.sort(key=lambda r: (-r["elo"], -r["points"], r["model_id"]))
    for rank, row in enumerate(leaderboard, 1):
        row["rank"] = rank
    return {
        "schema_version": 1,
        "provisional": provisional,
        "generated_utc": utc_now(),
        "games_completed": len(games),
        "models": model_ids,
        "overall": overall,
        "bradley_terry": {
            "ratings": bt["ratings"], "ci95": boot["ci95"], "converged": bt["converged"],
            "bounded_low": bt["bounded_low"], "bounded_high": bt["bounded_high"],
        },
        "leaderboard": leaderboard,
        "pairwise": tables["pairs"],
        "holm": tables["holm"],
        "score_matrix": tables["score_matrix"],
        "wdl_matrix": tables["wdl_matrix"],
        "elo_matrix": tables["elo_matrix"],
        "methods": {
            "rating_model": "Bradley-Terry (MM), mean-centred Elo, draws = half point",
            "confidence": "opening-cluster bootstrap percentile 95% CI",
            "pairwise_test": "paired-opening cluster z-test, Holm-Bonferroni corrected",
            "bootstrap_resamples": resamples,
            "bootstrap_seed": seed,
            "alpha": alpha,
        },
    }


def write_csv_tables(data_dir: Path, completed: dict, pairing_states: list[dict],
                     base_specs: dict, ext_specs: dict, failed_ids: set) -> None:
    stats_dir = data_dir / "statistics"
    stats_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(completed.values(), key=lambda g: (g["pairing_id"], g["opening_idx"], g["color_tag"]))
    results_path = stats_dir / "RESULTS.csv"
    cols = [
        "game_id", "pairing_id", "model_a", "model_b", "white", "black", "white_is_a",
        "opening_idx", "opening_name", "opening_family", "result", "score_a", "termination",
        "winner", "plies", "engine_plies", "duration_s", "illegal_by", "crash_by",
        "time_forfeit_by", "white_avg_move_ms", "black_avg_move_ms",
        "white_avg_nodes", "black_avg_nodes", "white_think_ms", "black_think_ms",
        "pgn_path", "game_path", "started_utc", "finished_utc",
    ]
    tmp = results_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for g in rows:
            s = g.get("summary") or {}
            w.writerow({
                "game_id": g["game_id"], "pairing_id": g["pairing_id"],
                "model_a": g["model_a"], "model_b": g["model_b"],
                "white": g["white"], "black": g["black"], "white_is_a": g["white_is_a"],
                "opening_idx": g["opening_idx"], "opening_name": g["opening_name"],
                "opening_family": g.get("opening_family", ""), "result": g["result"],
                "score_a": g["score_a"], "termination": g["termination"],
                "winner": g.get("winner") or "", "plies": g["plies"],
                "engine_plies": g.get("engine_plies", ""), "duration_s": g["duration_s"],
                "illegal_by": g.get("illegal_by") or "", "crash_by": g.get("crash_by") or "",
                "time_forfeit_by": g.get("time_forfeit_by") or "",
                "white_avg_move_ms": s.get("white_avg_move_ms", ""),
                "black_avg_move_ms": s.get("black_avg_move_ms", ""),
                "white_avg_nodes": s.get("white_avg_nodes", ""),
                "black_avg_nodes": s.get("black_avg_nodes", ""),
                "white_think_ms": s.get("white_think_ms", ""),
                "black_think_ms": s.get("black_think_ms", ""),
                "pgn_path": g.get("pgn_path", ""), "game_path": g.get("game_path", ""),
                "started_utc": g.get("started_utc", ""), "finished_utc": g.get("finished_utc", ""),
            })
    os.replace(tmp, results_path)
    pairings_path = stats_dir / "PAIRINGS.csv"
    pcols = [
        "pairing_id", "pairing_dir", "model_a", "model_b", "status", "extended",
        "extension_reason", "games_planned", "games_completed", "games_failed",
        "wins_a", "draws", "losses_a", "points_a", "score_pct_a",
        "started_utc", "finished_utc",
    ]
    tmp = pairings_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pcols)
        w.writeheader()
        for ps in pairing_states:
            pid = ps["pairing_id"]
            planned = base_specs[pid] + (ext_specs[pid] if ps.get("extended") else [])
            games = [completed[s["game_id"]] for s in planned if s["game_id"] in completed]
            pts_a = sum(ts.game_score_for(g, ps["model_a"]) for g in games)
            w_a = sum(1 for g in games if ts.game_score_for(g, ps["model_a"]) == 1.0)
            dr = sum(1 for g in games if ts.game_score_for(g, ps["model_a"]) == 0.5)
            l_a = sum(1 for g in games if ts.game_score_for(g, ps["model_a"]) == 0.0)
            dec = ps.get("extension_decision") or {}
            w.writerow({
                "pairing_id": pid, "pairing_dir": ps["pairing_dir"],
                "model_a": ps["model_a"], "model_b": ps["model_b"],
                "status": ps.get("status", "pending"),
                "extended": "" if ps.get("extended") is None else str(bool(ps["extended"])).lower(),
                "extension_reason": dec.get("reason", ""),
                "games_planned": len(planned), "games_completed": len(games),
                "games_failed": sum(1 for s in planned if s["game_id"] in failed_ids),
                "wins_a": w_a, "draws": dr, "losses_a": l_a,
                "points_a": round(pts_a, 2),
                "score_pct_a": round(100.0 * pts_a / len(games), 2) if games else "",
                "started_utc": ps.get("started_utc") or "",
                "finished_utc": ps.get("finished_utc") or "",
            })
    os.replace(tmp, pairings_path)


class Controller:
    """Polls control/command.json written by the arena server."""

    def __init__(self, data_dir: Path, last_applied: int, start_ms: int):
        self.cmd_path = data_dir / "control/command.json"
        self.last_applied = int(last_applied or 0)
        self.start_ms = int(start_ms)

    def poll(self):
        if not self.cmd_path.exists():
            return None
        try:
            cmd = json.loads(self.cmd_path.read_text())
        except Exception:
            return None
        seq = int(cmd.get("cmd_seq", 0) or 0)
        if seq <= self.last_applied:
            return None
        self.last_applied = seq
        if int(cmd.get("ts_ms", 0) or 0) < self.start_ms - 500:
            return None
        return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=str(ROOT / "artifacts/phase14/all_vs_all/configs/tournament_config.yaml"),
    )
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg_path = cfg_path.resolve()
    config_bytes = cfg_path.read_bytes()
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    config = yaml.safe_load(config_bytes)
    data_dir = (ROOT / config["data_dir"]).resolve()
    for sub in ("matches", "games", "pgn", "events", "statistics", "reports",
                "logs", "runtime", "control"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    engine_binary = ROOT / config["engine"]["binary"]
    engine_sha = sha256_file(engine_binary)
    if engine_sha != config["engine"]["binary_sha256"]:
        print(f"engine sha mismatch: {engine_sha}", file=sys.stderr)
        return 2
    openings_path = data_dir / config["openings"]["file"]
    if not openings_path.exists() or sha256_file(openings_path) != config["openings"]["sha256"]:
        print("openings file missing or sha mismatch", file=sys.stderr)
        return 2
    openings = json.loads(openings_path.read_text())
    for m in config["models"]:
        p = ROOT / m["nnue_path"]
        if not p.exists():
            print(f"missing model file: {p}", file=sys.stderr)
            return 2
        if sha256_file(p) != m["sha256"]:
            print(f"model sha mismatch: {m['model_id']}", file=sys.stderr)
            return 2
    model_meta = {m["model_id"]: m for m in config["models"]}
    model_ids = list(model_meta)

    lock_path = data_dir / "runtime/runner.lock"
    if lock_path.exists():
        try:
            lock = json.loads(lock_path.read_text())
        except Exception:
            lock = {}
        lpid = int(lock.get("pid", 0) or 0)
        if lpid and lpid != os.getpid() and pid_alive(lpid):
            print(f"another runner is active (pid {lpid}); refusing duplicate launch", file=sys.stderr)
            return 3
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
    start_ms = int(time.time() * 1000)
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    os.write(fd, json.dumps({"pid": os.getpid(), "started_ms": start_ms,
                             "config": str(cfg_path)}).encode())
    os.close(fd)

    bus = None
    ex = None
    try:
        state_path = data_dir / "tournament_state.json"
        prev_state = json.loads(state_path.read_text()) if state_path.exists() else None
        if prev_state and prev_state.get("status") == "completed" and prev_state.get("completed_utc"):
            print("tournament already completed; nothing to do")
            return 0
        validated = load_and_validate(data_dir, config, openings, config_sha)
        base_specs = validated["base_specs"]
        ext_specs = validated["ext_specs"]
        specs = validated["specs"]
        completed = validated["completed"]
        corrupt = validated["corrupt"]
        duplicates = validated["duplicates"]
        pgn_regenerated = validated["pgn_regenerated"]

        events_path = data_dir / "events/events.jsonl"
        incomplete = detect_incomplete_from_events(events_path, completed)
        for item in incomplete:
            append_jsonl(data_dir / "statistics/incomplete_attempts.jsonl", item)

        for path_name in ("statistics/corrupt_records.jsonl", "statistics/failed_games.jsonl",
                          "statistics/games_index.jsonl"):
            if (data_dir / path_name).exists() and path_name == "statistics/games_index.jsonl":
                pass
        # Rebuild the compact game index from the validated completed set.
        index_tmp = data_dir / "statistics/games_index.jsonl.tmp"
        with open(index_tmp, "w", encoding="utf-8") as f:
            for g in sorted(completed.values(), key=lambda x: (x["pairing_id"], x["opening_idx"], x["color_tag"])):
                f.write(json.dumps(g, separators=(",", ":")) + "\n")
        os.replace(index_tmp, data_dir / "statistics/games_index.jsonl")

        state = dict(prev_state or {})
        resumed = prev_state is not None and (len(completed) > 0 or bool(prev_state))
        run_id = str(uuid.uuid4())
        tournament_id = state.get("tournament_id") or str(uuid.uuid4())
        state["tournament_id"] = tournament_id
        state["run_id"] = run_id
        state["config_sha256"] = config_sha
        state["mode"] = config.get("mode", "full")
        state["started_utc"] = state.get("started_utc") or utc_now()
        state["resume_count"] = int(state.get("resume_count", 0)) + (1 if resumed else 0)
        state["runner_pid"] = os.getpid()
        state["status"] = "running"
        state["completed_utc"] = None if not prev_state else state.get("completed_utc")
        state["corrupt_records"] = corrupt
        state["duplicate_records"] = duplicates
        state["incomplete_games"] = incomplete
        state["pgn_regenerated"] = pgn_regenerated
        state["models"] = [
            {"model_id": m["model_id"], "eligibility": m["eligibility"], "arch": m["arch"],
             "sha256": m["sha256"], "nnue_path": m["nnue_path"], "parameter_count": m["parameter_count"]}
            for m in config["models"]
        ]
        state["engine"] = config["engine"]

        controller = Controller(data_dir, state.get("last_applied_cmd_seq", 0), start_ms)
        pairing_states = []
        for p in config["pairings"]:
            pid = p["pairing_id"]
            ps = {
                "pairing_id": pid,
                "pairing_dir": p["pairing_dir"],
                "model_a": p["model_a"],
                "model_b": p["model_b"],
                "status": "pending",
                "base_games_planned": len(base_specs[pid]),
                "extension_games_planned": len(ext_specs[pid]),
                "final_games_planned": len(base_specs[pid]),
                "games_completed": 0,
                "base_games_completed": 0,
                "extension_games_completed": 0,
                "games_failed": 0,
                "extended": None,
                "extension_decision": None,
                "started_utc": None,
                "finished_utc": None,
                "started_emitted": False,
                "previously_completed": False,
            }
            pj = data_dir / "matches" / p["pairing_dir"] / "pairing.json"
            if pj.exists():
                try:
                    meta = json.loads(pj.read_text())
                except Exception:
                    meta = {}
                if meta.get("extended") is not None:
                    ps["extended"] = bool(meta["extended"])
                    ps["extension_decision"] = meta.get("extension_decision")
                    ps["final_games_planned"] = len(base_specs[pid]) + (
                        len(ext_specs[pid]) if ps["extended"] else 0
                    )
                if meta.get("started_utc"):
                    ps["started_utc"] = meta["started_utc"]
                    ps["started_emitted"] = True
                if meta.get("status") == "completed":
                    ps["previously_completed"] = True
            pairing_states.append(ps)

        failed_ids: set[str] = set()
        active_meta: dict[str, dict] = {}

        def recount(ps: dict) -> None:
            pid = ps["pairing_id"]
            b = sum(1 for s in base_specs[pid] if s["game_id"] in completed)
            e = sum(1 for s in ext_specs[pid] if s["game_id"] in completed)
            planned = base_specs[pid] + (ext_specs[pid] if ps.get("extended") else [])
            f = sum(1 for s in planned if s["game_id"] in failed_ids)
            ps["base_games_completed"] = b
            ps["extension_games_completed"] = e
            ps["games_completed"] = b + e
            ps["games_failed"] = f

        for ps in pairing_states:
            recount(ps)

        def progress() -> dict:
            for ps in pairing_states:
                recount(ps)
            planned_total = sum(ps["final_games_planned"] for ps in pairing_states)
            games_failed = sum(ps["games_failed"] for ps in pairing_states)
            pc = sum(1 for ps in pairing_states if ps["status"] == "completed")
            pi = sum(1 for ps in pairing_states if ps["status"] == "incomplete")
            return {
                "models_registered": len(model_ids),
                "pairings_total": len(pairing_states),
                "pairings_completed": pc,
                "pairings_incomplete": pi,
                "pairings_pending": len(pairing_states) - pc - pi,
                "games_completed": len(completed),
                "games_planned_current": planned_total,
                "games_failed": games_failed,
                "games_remaining": max(0, planned_total - len(completed) - games_failed),
                "extensions_applied": sum(1 for ps in pairing_states if ps.get("extended")),
                "incomplete_attempts": len(incomplete),
            }

        def pairing_meta(ps: dict, status: str | None = None) -> dict:
            pid = ps["pairing_id"]
            planned = base_specs[pid] + (ext_specs[pid] if ps.get("extended") else [])
            games = [completed[s["game_id"]] for s in planned if s["game_id"] in completed]
            pts_a = sum(ts.game_score_for(g, ps["model_a"]) for g in games)
            return {
                "pairing_id": pid,
                "pairing_dir": ps["pairing_dir"],
                "model_a": ps["model_a"],
                "model_b": ps["model_b"],
                "status": status or ps.get("status", "pending"),
                "extended": ps.get("extended"),
                "extension_decision": ps.get("extension_decision"),
                "games_planned": len(planned),
                "games_completed": len(games),
                "games_failed": sum(1 for s in planned if s["game_id"] in failed_ids),
                "wins_a": sum(1 for g in games if ts.game_score_for(g, ps["model_a"]) == 1.0),
                "draws": sum(1 for g in games if ts.game_score_for(g, ps["model_a"]) == 0.5),
                "losses_a": sum(1 for g in games if ts.game_score_for(g, ps["model_a"]) == 0.0),
                "points_a": round(pts_a, 2),
                "score_pct_a": round(100.0 * pts_a / len(games), 2) if games else None,
                "started_utc": ps.get("started_utc"),
                "finished_utc": ps.get("finished_utc"),
            }

        def write_pairing(ps: dict, status: str | None = None) -> None:
            atomic_write_json(
                data_dir / "matches" / ps["pairing_dir"] / "pairing.json",
                pairing_meta(ps, status),
            )

        def save_state() -> None:
            for ps in pairing_states:
                recount(ps)
            state["status"] = state.get("status", "running")
            state["updated_utc"] = utc_now()
            state["runner_pid"] = os.getpid()
            state["last_event_seq"] = bus.seq
            state["last_applied_cmd_seq"] = controller.last_applied
            state["active_games"] = [active_meta[g] for g in sorted(active_meta)]
            state["pairings"] = [
                {
                    "pairing_id": ps["pairing_id"],
                    "pairing_dir": ps["pairing_dir"],
                    "model_a": ps["model_a"],
                    "model_b": ps["model_b"],
                    "status": ps["status"],
                    "extended": ps.get("extended"),
                    "final_games_planned": ps["final_games_planned"],
                    "base_games_planned": ps["base_games_planned"],
                    "games_completed": ps["games_completed"],
                    "games_failed": ps["games_failed"],
                    "started_utc": ps.get("started_utc"),
                    "finished_utc": ps.get("finished_utc"),
                }
                for ps in pairing_states
            ]
            state["counts"] = progress()
            atomic_write_json(state_path, state)

        events_path = data_dir / "events/events.jsonl"
        bus = EventBus(events_path)

        initial_stats = compute_live_statistics(completed, config, model_meta, effective_openings_count(config, openings),
                                                provisional=True)
        atomic_write_json(data_dir / "statistics/live_statistics.json", initial_stats)
        state["leaderboard"] = initial_stats["leaderboard"]
        state["leader"] = initial_stats["leaderboard"][0] if initial_stats["leaderboard"] else None
        state["counts"] = progress()

        workers = int(config["tournament"]["workers"])
        ext_cfg = config["adaptive_extension"]
        ctx = {
            "bus": bus, "abort_event": threading.Event(), "config": config,
            "models": model_meta, "openings": openings, "paths": {"data_dir": data_dir},
            "engine_binary": engine_binary, "engine_sha256": engine_sha,
            "config_sha256": config_sha,
        }
        abort_event = ctx["abort_event"]

        bus.emit("tournament_started", {
            "tournament_id": tournament_id,
            "run_id": run_id,
            "mode": config.get("mode", "full"),
            "config_sha256": config_sha,
            "resumed": resumed,
            "resume_count": state["resume_count"],
            "models": state["models"],
            "pairings_total": len(pairing_states),
            "games_base_expected": sum(len(v) for v in base_specs.values()),
            "games_max_expected": sum(len(base_specs[k]) + len(ext_specs[k]) for k in base_specs),
            "workers": workers,
            "openings_sha256": config["openings"]["sha256"],
            "engine": config["engine"],
            "time_control": config["time_control"],
            "completed_games_before_start": len(completed),
            "corrupt_records_detected": len(corrupt),
            "duplicate_records_detected": len(duplicates),
            "pgn_regenerated": pgn_regenerated,
            "incomplete_games_detected": len(incomplete),
            "leaderboard": state["leaderboard"],
        }, fsync=True)
        if resumed:
            bus.emit("tournament_resumed", {
                "run_id": run_id, "resume_count": state["resume_count"],
                "games_completed": len(completed),
            }, fsync=True)
        save_state()

        def finalize_pairing(ps: dict) -> None:
            recount(ps)
            pid = ps["pairing_id"]
            planned = base_specs[pid] + (ext_specs[pid] if ps.get("extended") else [])
            all_done = all(s["game_id"] in completed for s in planned)
            n_failed = sum(1 for s in planned if s["game_id"] in failed_ids)
            ps["status"] = "completed" if all_done else "incomplete"
            ps["finished_utc"] = utc_now()
            was_done = ps.get("previously_completed") and ps["status"] == "completed"
            write_pairing(ps, ps["status"])
            ps["previously_completed"] = ps["status"] == "completed"
            if not was_done:
                meta = pairing_meta(ps, ps["status"])
                bus.emit("pairing_finished", {
                    **meta, "progress": progress(),
                }, fsync=True)
                save_state()

        def prepare_pairing(ps: dict) -> list[dict]:
            pid = ps["pairing_id"]
            base = base_specs[pid]
            ext = ext_specs[pid]
            pending_base = [
                s for s in base
                if s["game_id"] not in completed and s["game_id"] not in failed_ids
            ]
            if pending_base:
                return pending_base
            if any(s["game_id"] in failed_ids for s in base):
                ps["incomplete_reason"] = "base_games_failed"
                return []
            if ext_cfg.get("enabled") and ps.get("extended") is None:
                base_games = [completed[s["game_id"]] for s in base]
                dec = ts.evaluate_extension(
                    base_games, ps["model_a"], ps["model_b"],
                    resamples=int(ext_cfg["bootstrap_resamples"]),
                    seed=int(ext_cfg["bootstrap_seed"]),
                    abs_elo_below=float(ext_cfg["trigger_abs_elo_below"]),
                    ci_width_above=float(ext_cfg["trigger_elo_ci_width_above"]),
                )
                ps["extended"] = bool(dec["extend"])
                ps["extension_decision"] = dec
                ps["final_games_planned"] = len(base) + (len(ext) if ps["extended"] else 0)
                write_pairing(ps, "in_progress")
                bus.emit("pairing_updated", {
                    "pairing_id": pid, "model_a": ps["model_a"], "model_b": ps["model_b"],
                    "extended": ps["extended"], "reasons": dec.get("reasons", []),
                    "extension_decision": dec.get("analysis"),
                    "final_games_planned": ps["final_games_planned"],
                }, fsync=True)
                save_state()
            if ps.get("extended"):
                pending_ext = [
                    s for s in ext
                    if s["game_id"] not in completed and s["game_id"] not in failed_ids
                ]
                if pending_ext:
                    return pending_ext
                if any(s["game_id"] in failed_ids for s in ext):
                    ps["incomplete_reason"] = "extension_games_failed"
                return []
            return []

        def handle_result(spec: dict, res: dict) -> None:
            gid = spec["game_id"]
            active_meta.pop(gid, None)
            res = res or {"status": "failed", "reason": "no result"}
            st = res.get("status")
            if st == "aborted":
                item = {
                    "detected_utc": utc_now(), "game_id": gid, "pairing_id": spec["pairing_id"],
                    "ply": res.get("ply"), "reason": "aborted_in_flight",
                    "action": "not_counted",
                }
                append_jsonl(data_dir / "statistics/incomplete_attempts.jsonl", item)
                state["incomplete_games"] = list(state.get("incomplete_games", [])) + [item]
                bus.emit("game_aborted", {
                    "game_id": gid, "pairing_id": spec["pairing_id"],
                    "white": spec["white"], "black": spec["black"],
                    "ply": res.get("ply"), "reason": "aborted_in_flight",
                })
                # A pause aborts in-flight games; put the spec back so it is
                # replayed after resume instead of the pairing finalizing empty.
                if not stop_requested and status not in ("stopping", "stopped"):
                    queue_specs.appendleft(spec)
                save_state()
                return
            if st == "failed":
                failed_ids.add(gid)
                item = {
                    "failed_utc": utc_now(), "game_id": gid,
                    "pairing_id": spec["pairing_id"], "reason": res.get("reason"),
                }
                append_jsonl(data_dir / "statistics/failed_games.jsonl", item)
                bus.emit("game_failed", {
                    "game_id": gid, "pairing_id": spec["pairing_id"],
                    "white": spec["white"], "black": spec["black"],
                    "reason": res.get("reason"),
                }, fsync=True)
                save_state()
                return
            rec = res.get("record")
            if not rec:
                handle_result(spec, {"status": "failed", "reason": "worker returned no record"})
                return
            if gid in completed:
                bus.emit("game_duplicate_ignored", {"game_id": gid, "pairing_id": spec["pairing_id"]})
                return
            comp = compact_summary(rec)
            completed[gid] = comp
            append_jsonl(data_dir / "statistics/games_index.jsonl", comp)
            stats = compute_live_statistics(completed, config, model_meta, effective_openings_count(config, openings),
                                            provisional=True)
            atomic_write_json(data_dir / "statistics/live_statistics.json", stats)
            state["leaderboard"] = stats["leaderboard"]
            state["leader"] = stats["leaderboard"][0] if stats["leaderboard"] else None
            save_state()
            s = comp.get("summary") or {}
            bus.emit("game_finished", {
                "game_id": gid, "pairing_id": spec["pairing_id"],
                "pairing_dir": spec["pairing_dir"],
                "model_a": spec["model_a"], "model_b": spec["model_b"],
                "white": spec["white"], "black": spec["black"],
                "white_is_a": spec["white_is_a"],
                "opening_idx": spec["opening_idx"], "opening_name": spec["opening_name"],
                "result": comp["result"], "score_a": comp["score_a"],
                "termination": comp["termination"], "winner": comp["winner"],
                "plies": comp["plies"], "duration_s": comp["duration_s"],
                "avg_move_ms": {"white": s.get("white_avg_move_ms"),
                                "black": s.get("black_avg_move_ms")},
                "avg_nodes": {"white": s.get("white_avg_nodes"),
                              "black": s.get("black_avg_nodes")},
                "game_path": comp["game_path"], "pgn_path": comp["pgn_path"],
                "progress": progress(),
            }, fsync=True)
            bus.emit("leaderboard_updated", {
                "provisional": True,
                "games_completed": len(completed),
                "leaderboard": stats["leaderboard"],
            })

        signal_flag = {"stop": False}

        def _sig(_signum, _frame):
            signal_flag["stop"] = True

        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)

        status = "running"
        stop_requested = False
        queue_specs: deque = deque()
        current_ps = None
        cursor = 0
        active: dict = {}
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=workers)

        def fill() -> bool:
            nonlocal current_ps, cursor
            while status == "running" and len(active) < workers:
                if not queue_specs:
                    if current_ps is not None:
                        if active:
                            break
                        # Re-check the pairing for unplayed games (for example
                        # ones aborted by pause) before finalizing it.
                        q = prepare_pairing(current_ps)
                        if q:
                            queue_specs.extend(q)
                        else:
                            finalize_pairing(current_ps)
                            cursor += 1
                            current_ps = None
                    while cursor < len(pairing_states) and current_ps is None:
                        ps = pairing_states[cursor]
                        q = prepare_pairing(ps)
                        if q:
                            current_ps = ps
                            if not ps.get("started_emitted"):
                                ps["started_emitted"] = True
                                ps["started_utc"] = utc_now()
                                ps["status"] = "in_progress"
                                bus.emit("pairing_started", {
                                    "pairing_id": ps["pairing_id"],
                                    "pairing_dir": ps["pairing_dir"],
                                    "model_a": ps["model_a"], "model_b": ps["model_b"],
                                    "games_planned_base": ps["base_games_planned"],
                                    "games_planned_final": ps["final_games_planned"],
                                    "progress": progress(),
                                }, fsync=True)
                                save_state()
                            queue_specs.extend(q)
                        else:
                            finalize_pairing(ps)
                            cursor += 1
                    if not queue_specs:
                        return cursor >= len(pairing_states) and current_ps is None
                if not queue_specs:
                    return cursor >= len(pairing_states) and current_ps is None
                spec = queue_specs.popleft()
                fut = ex.submit(play_game, spec, ctx)
                active[fut] = spec
                active_meta[spec["game_id"]] = {
                    "game_id": spec["game_id"],
                    "pairing_id": spec["pairing_id"],
                    "pairing_dir": spec["pairing_dir"],
                    "model_a": spec["model_a"], "model_b": spec["model_b"],
                    "white": spec["white"], "black": spec["black"],
                    "opening_idx": spec["opening_idx"],
                    "opening_name": spec["opening_name"],
                    "game_number": 2 * spec["opening_idx"] + (1 if spec["color_tag"] == "wA" else 2) + 1,
                    "started_utc": utc_now(),
                }
            return False

        last_state_hb = time.time()
        last_csv = time.time()
        while True:
            for f in [f for f in list(active) if f.done()]:
                spec = active.pop(f)
                try:
                    res = f.result()
                except Exception:
                    res = {"status": "failed", "reason": "worker exception: " + traceback.format_exc()}
                handle_result(spec, res)
            if signal_flag["stop"] and status in ("running", "paused"):
                signal_flag["stop"] = False
                stop_requested = True
                abort_event.set()
                status = "stopping"
                state["status"] = "stopping"
                save_state()
            cmd = controller.poll()
            if cmd:
                action = cmd.get("action")
                if action == "pause" and status == "running":
                    abort_event.set()
                    status = "pausing"
                    state["status"] = "pausing"
                    save_state()
                elif action == "resume" and status == "paused":
                    abort_event.clear()
                    status = "running"
                    state["status"] = "running"
                    bus.emit("tournament_resumed", {
                        "run_id": run_id, "resume_count": state["resume_count"],
                        "games_completed": len(completed), "after_pause": True,
                    }, fsync=True)
                    save_state()
                elif action == "stop" and status in ("running", "paused"):
                    stop_requested = True
                    abort_event.set()
                    status = "stopping"
                    state["status"] = "stopping"
                    save_state()
            if status == "pausing":
                if active:
                    time.sleep(0.05)
                    continue
                status = "paused"
                state["status"] = "paused"
                bus.emit("tournament_paused", {
                    "run_id": run_id, "games_completed": len(completed),
                    "counts": progress(),
                }, fsync=True)
                save_state()
                continue
            if status == "paused":
                time.sleep(0.1)
                continue
            if status == "stopping":
                if active:
                    time.sleep(0.05)
                    continue
                status = "stopped"
                break
            if status == "running":
                all_done = fill()
                if all_done and not active:
                    status = "completed"
                    break
            now = time.time()
            if now - last_state_hb > 2.0:
                save_state()
                last_state_hb = now
            if now - last_csv > 30.0:
                write_csv_tables(data_dir, completed, pairing_states, base_specs, ext_specs, failed_ids)
                last_csv = now
            time.sleep(0.02 if active else 0.02)

        ex.shutdown(wait=True)
        ex = None
        write_csv_tables(data_dir, completed, pairing_states, base_specs, ext_specs, failed_ids)
        if status == "stopped":
            state["status"] = "stopped"
            state["stopped_utc"] = utc_now()
            save_state()
            bus.emit("tournament_stopped", {
                "run_id": run_id, "reason": "user_stop" if stop_requested else "signal",
                "games_completed": len(completed), "counts": progress(),
            }, fsync=True)
        elif status == "completed":
            final_stats = compute_live_statistics(completed, config, model_meta, effective_openings_count(config, openings),
                                                  provisional=True)
            atomic_write_json(data_dir / "statistics/live_statistics.json", final_stats)
            state["leaderboard"] = final_stats["leaderboard"]
            state["leader"] = final_stats["leaderboard"][0] if final_stats["leaderboard"] else None
            state["status"] = "completed"
            state["completed_utc"] = utc_now()
            save_state()
            bus.emit("tournament_completed", {
                "run_id": run_id, "completed_utc": state["completed_utc"],
                "counts": progress(), "leaderboard": final_stats["leaderboard"],
            }, fsync=True)
        return 0
    finally:
        if ex is not None:
            ex.shutdown(wait=False)
        if bus is not None:
            bus.close()
        try:
            lock = json.loads(lock_path.read_text())
            if int(lock.get("pid", 0) or 0) == os.getpid():
                lock_path.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
