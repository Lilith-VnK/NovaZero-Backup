"""Phase 13 corrected UCI match runner.

Fixes the Phase 12 runner defects: complete move history, setoption support
with verification, two-sided forfeits/illegal moves/overruns, UCI transcript
logging, engine/environment metadata, and likelihood-based Elo intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "maia"))
from novazero.gauntlet import DEFAULT_OPENINGS  # noqa: E402
from openings import OPENING_BANK as MAIA_OPENINGS  # noqa: E402
from experimental.phase13.tools.openings_bank import EXTRA_50  # noqa: E402

PROTOCOL = "phase13_corrected_v1"
START_FEN = chess.STARTING_FEN


def parse_tc(text: str) -> dict:
    kind, _, val = text.partition(":")
    if kind == "nodes":
        return {"kind": "nodes", "nodes": int(val)}
    if kind == "movetime":
        return {"kind": "movetime", "movetime_ms": float(val)}
    if kind == "clock":
        init_s, _, inc_s = val.partition("+")
        initial_ms = int(round(float(init_s) * 1000))
        increment_ms = int(round(float(inc_s) * 1000)) if inc_s else 0
        if initial_ms <= 0:
            raise SystemExit(f"clock time control needs a positive initial time, got {text!r}")
        return {"kind": "clock", "initial_ms": initial_ms, "increment_ms": increment_ms}
    raise SystemExit(f"unknown time control {text!r} (use nodes:N, movetime:MS or clock:SEC+INC)")


def opening_bank(name: str) -> list[list[str]]:
    if name == "default":
        return [list(o) for o in DEFAULT_OPENINGS]
    if name == "maia50":
        return [list(o) for o in MAIA_OPENINGS]
    if name == "phase13_100":
        return [list(o) for o in MAIA_OPENINGS] + [list(o) for o in EXTRA_50]
    p = Path(name)
    if p.exists():
        data = json.loads(p.read_text())
        return [list(o) for o in data]
    raise SystemExit(f"unknown opening bank {name!r}")


def validate_openings(bank: list[list[str]]) -> None:
    if len(set(tuple(o) for o in bank)) != len(bank):
        raise ValueError("duplicate openings in bank")
    for line in bank:
        board = chess.Board()
        for uci in line:
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                raise ValueError(f"illegal opening line {line}: {uci}")
            board.push(mv)


def initial_position_command(initial_fen: str, moves: list[str]) -> str:
    base = "startpos" if initial_fen == START_FEN else f"fen {initial_fen}"
    if moves:
        return f"position {base} moves {' '.join(moves)}"
    return f"position {base}"


def option_pairs(items: list[str] | None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in items or []:
        if "=" in item:
            name, value = item.split("=", 1)
        elif " " in item:
            name, value = item.split(" ", 1)
        else:
            raise ValueError(f"option must be NAME=VALUE, got {item!r}")
        name, value = name.strip(), value.strip()
        if not name:
            raise ValueError(f"empty option name in {item!r}")
        out.append((name, value))
    return out


def sha256_file(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hardware_info() -> dict:
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    mem_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_kb = int(line.split()[1])
                break
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cpu_model": cpu,
        "memory_kb": mem_kb,
        "python": sys.version.split()[0],
    }


class EngineProcess:
    def __init__(self, cmd: list[str], env_extra: dict[str, str], transcript_path: Path | None):
        env = os.environ.copy()
        env.update(env_extra or {})
        self.cmd = cmd
        self.transcript_path = transcript_path
        self.transcript: list[tuple[str, str]] = []
        self.lines: list[str] = []
        self.cursor = 0
        self.cond = threading.Condition()
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env,
        )
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()

    def _read_loop(self):
        try:
            for line in self.proc.stdout:
                with self.cond:
                    self.lines.append(line.rstrip("\n"))
                    self.cond.notify_all()
        except Exception:
            pass
        with self.cond:
            self.cond.notify_all()

    def send(self, cmd: str):
        self.transcript.append((">>", cmd))
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except Exception:
            pass

    def _record(self, line: str):
        self.transcript.append(("<<", line))

    def wait_for(self, predicate, timeout: float) -> str:
        deadline = time.perf_counter() + timeout
        while True:
            with self.cond:
                while self.cursor < len(self.lines):
                    line = self.lines[self.cursor]
                    self.cursor += 1
                    self._record(line)
                    if predicate(line):
                        return line
                if self.proc.poll() is not None and self.cursor >= len(self.lines):
                    raise RuntimeError(f"engine exited rc={self.proc.returncode}")
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError("timeout waiting for engine response")
                self.cond.wait(remaining)

    def handshake(self, requested_options: list[tuple[str, str]]) -> dict:
        self.send("uci")
        info = {"name": "", "author": "", "options": {}}
        while True:
            line = self.wait_for(lambda s: s.strip() == "uciok" or s.startswith("id ") or s.startswith("option "), 30.0)
            if line.startswith("id name "):
                info["name"] = line[len("id name "):].strip()
            elif line.startswith("id author "):
                info["author"] = line[len("id author "):].strip()
            elif line.startswith("option "):
                toks = line.split()
                if len(toks) >= 4 and toks[1] == "name":
                    ti = toks.index("type") if "type" in toks else len(toks)
                    name = " ".join(toks[2:ti])
                    default = ""
                    if "default" in toks:
                        di = toks.index("default") + 1
                        end = len(toks)
                        for kw in ("min", "max", "var"):
                            if kw in toks[di:]:
                                end = min(end, di + toks[di:].index(kw))
                        default = " ".join(toks[di:end])
                    entry = {"default": default, "raw": line}
                    for kw in ("min", "max"):
                        if kw in toks:
                            idx = toks.index(kw) + 1
                            if idx < len(toks):
                                entry[kw] = toks[idx]
                    info["options"][name] = entry
            else:
                break
        opts_l = {k.lower(): k for k in info["options"]}
        for name, value in requested_options:
            if name.lower() not in opts_l:
                raise ValueError(f"unsupported UCI option {name!r} for {info['name']!r}; "
                                 f"advertised={sorted(info['options'])}")
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        while True:
            line = self.wait_for(lambda s: s.strip() == "readyok", 30.0)
            if line.strip() == "readyok":
                break
        info["requested_options"] = [{"name": k, "value": v} for k, v in requested_options]
        info["accepted_options"] = [{"name": opts_l[k.lower()], "value": v} for k, v in requested_options]
        self.send("ucinewgame")
        self.send("isready")
        self.wait_for(lambda s: s.strip() == "readyok", 30.0)
        return info

    def close(self, path: Path | None):
        try:
            self.send("quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                for direction, line in self.transcript:
                    f.write(f"{direction} {line}\n")


def termination_reason(board: chess.Board) -> tuple[str, str | None]:
    if board.is_checkmate():
        return "checkmate", ("white" if board.turn == chess.BLACK else "black")
    if board.is_stalemate():
        return "stalemate", None
    if board.is_insufficient_material():
        return "insufficient_material", None
    if board.is_repetition(3):
        return "threefold_repetition", None
    if board.is_fivefold_repetition():
        return "fivefold_repetition", None
    if board.is_seventyfive_moves():
        return "seventyfive_moves", None
    if board.can_claim_fifty_moves():
        return "fifty_moves", None
    return "", None


def play_game(job: dict) -> dict:
    tc = job["tc"]
    tc_opp = job.get("tc_opponent") or tc
    opening = job["opening"]
    initial_fen = job.get("initial_fen") or START_FEN
    cand_white = job["candidate_white"]
    max_plies = job["max_plies"]
    tdir = Path(job["transcript_dir"]) if job.get("transcript_dir") else None
    board = chess.Board(initial_fen)
    history: list[str] = []
    for uci in opening:
        mv = chess.Move.from_uci(uci)
        board.push(mv)
        history.append(uci)
    procs: dict[str, EngineProcess] = {}
    meta: dict[str, dict] = {}
    forfeits = {"candidate": False, "opponent": False}
    illegal = {"candidate": 0, "opponent": 0}
    time_forfeits = {"candidate": False, "opponent": False}
    overruns = {"candidate": 0, "opponent": 0}
    term = ""
    winner = None
    moves: list[str] = []
    cand_times: list[float] = []
    opp_times: list[float] = []
    if tc["kind"] == "clock":
        if tc_opp["kind"] != "clock":
            raise ValueError("clock time control requires both sides to use clock")
        clocks = {"cand": int(tc["initial_ms"]), "opp": int(tc_opp["initial_ms"])}
    else:
        clocks = {}
    for side in ("cand", "opp"):
        side_name = "candidate" if side == "cand" else "opponent"
        cmd = job[f"{side_name}_cmd"]
        env = job[f"{side_name}_env"]
        opts = job[f"{side_name}_options"]
        tpath = tdir / f"game_{job['game']:04d}_{side}.uci.log" if tdir else None
        p = EngineProcess(cmd, env, tpath)
        procs[side] = p
        try:
            m = p.handshake(opts)
        except Exception as exc:
            forfeits[side_name] = True
            term = f"startup_error:{side_name}:{exc}"
            winner = ("black" if cand_white else "white") if side == "cand" else ("white" if cand_white else "black")
            meta[side] = {"error": str(exc), "cmd": cmd, "binary_sha256": sha256_file(cmd[0]) if cmd else ""}
            for s2, p2 in procs.items():
                p2.close(tdir / f"game_{job['game']:04d}_{s2}.uci.log" if tdir else None)
            return _record(job, list(opening), moves, term, winner, overruns, forfeits, illegal,
                           time_forfeits, cand_times, opp_times, meta, 0.0)
        m["cmd"] = cmd
        m["binary_sha256"] = sha256_file(cmd[0]) if cmd else ""
        meta[side] = m

    t0 = time.perf_counter()
    try:
        while True:
            reason, w = termination_reason(board)
            if reason:
                term = reason
                winner = w
                break
            if len(moves) + len(opening) >= max_plies:
                term = "max_plies_draw"
                break
            cand_turn = (board.turn == chess.WHITE) == cand_white
            who = "cand" if cand_turn else "opp"
            side_name = "candidate" if cand_turn else "opponent"
            proc = procs[who]
            proc.send(initial_position_command(initial_fen, history))
            tcs = tc if cand_turn else tc_opp
            mt = tcs.get("movetime_ms", 0) / 1000.0 if tcs["kind"] == "movetime" else 0.0
            if tcs["kind"] == "nodes":
                go = f"go nodes {tcs['nodes']}"
                wait_timeout = max(30.0, mt * 30 + 10)
            elif tcs["kind"] == "movetime":
                go = f"go movetime {int(tcs['movetime_ms'])}"
                wait_timeout = max(30.0, mt * 30 + 10)
            else:
                w_clock = clocks["cand"] if cand_white else clocks["opp"]
                b_clock = clocks["opp"] if cand_white else clocks["cand"]
                w_inc = tc["increment_ms"] if cand_white else tc_opp["increment_ms"]
                b_inc = tc_opp["increment_ms"] if cand_white else tc["increment_ms"]
                go = f"go wtime {w_clock} btime {b_clock} winc {w_inc} binc {b_inc}"
                wait_timeout = max(5.0, clocks[who] / 1000.0 + 5.0)
            proc.send(go)
            ts = time.perf_counter()
            try:
                line = proc.wait_for(lambda s: s.startswith("bestmove "), timeout=wait_timeout)
            except Exception as exc:
                forfeits[side_name] = True
                if "timeout" in str(exc).lower():
                    time_forfeits[side_name] = True
                term = f"engine_error:{side_name}:{exc}"
                winner = "black" if (board.turn == chess.WHITE) else "white"
                break
            dt = time.perf_counter() - ts
            if cand_turn:
                cand_times.append(round(dt, 4))
            else:
                opp_times.append(round(dt, 4))
            if tcs["kind"] == "movetime":
                if dt > mt * 1.5 + 0.15:
                    overruns[side_name] += 1
                if dt > mt * 3.0 + 0.5:
                    forfeits[side_name] = True
                    time_forfeits[side_name] = True
                    term = f"time_forfeit:{side_name}"
                    winner = "black" if board.turn == chess.WHITE else "white"
                    break
            elif tcs["kind"] == "clock":
                clocks[who] -= int(round(dt * 1000))
                if clocks[who] <= 0:
                    forfeits[side_name] = True
                    time_forfeits[side_name] = True
                    term = f"time_forfeit:{side_name}"
                    winner = "black" if board.turn == chess.WHITE else "white"
                    break
            parts = line.split()
            best = parts[1] if len(parts) > 1 else ""
            try:
                mv = chess.Move.from_uci(best) if best and best != "(none)" else None
            except ValueError:
                mv = None
            if mv is None or mv not in board.legal_moves:
                illegal[side_name] += 1
                forfeits[side_name] = True
                term = f"illegal_move:{side_name}:{best}"
                winner = "black" if board.turn == chess.WHITE else "white"
                break
            board.push(mv)
            moves.append(mv.uci())
            history.append(mv.uci())
    finally:
        wall = time.perf_counter() - t0
        for side, p in procs.items():
            p.close(tdir / f"game_{job['game']:04d}_{side}.uci.log" if tdir else None)
    return _record(job, list(opening), moves, term, winner, overruns, forfeits, illegal,
                   time_forfeits, cand_times, opp_times, meta, wall)


def _record(job, opening, moves, term, winner, overruns, forfeits, illegal,
            time_forfeits, cand_times, opp_times, meta, wall):
    cand_white = job["candidate_white"]
    if winner is None:
        result = "1/2-1/2"
        score = 0.5
    else:
        if winner in ("cand", "opp"):
            cand_won = winner == "cand"
        else:
            cand_won = (winner == "white") == cand_white
        score = 1.0 if cand_won else 0.0
        result = "1-0" if (winner == "white" or (winner == "cand" and cand_white) or (winner == "opp" and not cand_white)) else "0-1"
    return {
        "game": job["game"],
        "opening_index": job.get("opening_index", 0),
        "opening": " ".join(opening),
        "initial_fen": job.get("initial_fen", START_FEN),
        "candidate_white": cand_white,
        "white": job["candidate_name"] if cand_white else job["opponent_name"],
        "black": job["opponent_name"] if cand_white else job["candidate_name"],
        "result": result,
        "score": score,
        "termination": term,
        "plies": len(opening) + len(moves),
        "moves": moves,
        "overruns": overruns["candidate"] + overruns["opponent"],
        "overruns_candidate": overruns["candidate"],
        "overruns_opponent": overruns["opponent"],
        "candidate_forfeit": forfeits["candidate"],
        "opponent_forfeit": forfeits["opponent"],
        "candidate_illegal_moves": illegal["candidate"],
        "opponent_illegal_moves": illegal["opponent"],
        "candidate_time_forfeit": time_forfeits["candidate"],
        "opponent_time_forfeit": time_forfeits["opponent"],
        "candidate_mean_move_s": round(sum(cand_times) / len(cand_times), 4) if cand_times else 0.0,
        "opponent_mean_move_s": round(sum(opp_times) / len(opp_times), 4) if opp_times else 0.0,
        "candidate_max_move_s": round(max(cand_times), 4) if cand_times else 0.0,
        "wall_seconds": round(wall, 2),
        "engine_meta": meta,
    }


def profile_elo_ci(wins: int, draws: int, losses: int) -> dict:
    """Profile-likelihood Elo CI treating draws as split points (n_eff = W+L+2D)."""
    n_eff = wins + losses + 2 * draws
    if n_eff == 0:
        return {"elo": 0.0, "ci95_low": None, "ci95_high": None, "method": "profile_likelihood_score",
                "n_eff": 0}
    k = wins + draws
    p = k / n_eff

    def elo_of(q: float) -> float:
        if q <= 0:
            return -float("inf")
        if q >= 1:
            return float("inf")
        return -400.0 * math.log10(1.0 / q - 1.0)

    def loglik(q: float) -> float:
        if q <= 0 or q >= 1:
            return -float("inf")
        return k * math.log(q) + (n_eff - k) * math.log(1 - q)

    elo = elo_of(p)
    delta = 1.9207294  # chi2_1(0.95)/2

    if p >= 1.0:
        # all wins: supremum loglik = 0 at q = 1; solve n * log q = -delta
        lo = math.exp(-delta / n_eff)
        hi = 1.0
        lo_elo, hi_elo = elo_of(lo), float("inf")
    elif p <= 0.0:
        # all losses: supremum loglik = 0 at q = 0; solve n * log(1-q) = -delta
        hi = 1.0 - math.exp(-delta / n_eff)
        lo = 0.0
        lo_elo, hi_elo = -float("inf"), elo_of(hi)
    else:
        target = loglik(p) - delta
        a, b = 0.0, p
        for _ in range(120):
            mid = (a + b) / 2
            if loglik(mid) > target:
                b = mid
            else:
                a = mid
        lo = (a + b) / 2
        a, b = p, 1.0
        for _ in range(120):
            mid = (a + b) / 2
            if loglik(mid) > target:
                a = mid
            else:
                b = mid
        hi = (a + b) / 2
        lo_elo, hi_elo = elo_of(lo), elo_of(hi)

    return {
        "elo": round(elo, 1) if math.isfinite(elo) else elo,
        "ci95_low": round(lo_elo, 1) if math.isfinite(lo_elo) else None,
        "ci95_high": round(hi_elo, 1) if math.isfinite(hi_elo) else None,
        "ci95_low_score": round(lo, 6), "ci95_high_score": round(hi, 6),
        "method": "profile_likelihood_score",
        "n_eff": n_eff,
        "mle_score": round(p, 6),
    }


def _aggregate(records: list[dict]) -> dict:
    n = len(records)
    wins = sum(1 for r in records if r["score"] == 1.0)
    losses = sum(1 for r in records if r["score"] == 0.0)
    draws = n - wins - losses
    return {
        "games": n, "wins": wins, "draws": draws, "losses": losses,
        "score": round((wins + 0.5 * draws) / max(n, 1), 4),
        "draw_rate": round(draws / max(n, 1), 4),
        "forfeit_rate": round(sum(1 for r in records if r["candidate_forfeit"] or r["opponent_forfeit"]) / max(n, 1), 4),
        "candidate_forfeits": sum(1 for r in records if r["candidate_forfeit"]),
        "opponent_forfeits": sum(1 for r in records if r["opponent_forfeit"]),
        "candidate_illegal_moves": sum(r["candidate_illegal_moves"] for r in records),
        "opponent_illegal_moves": sum(r["opponent_illegal_moves"] for r in records),
        "overruns": sum(r["overruns"] for r in records),
        "overruns_candidate": sum(r["overruns_candidate"] for r in records),
        "overruns_opponent": sum(r["overruns_opponent"] for r in records),
        **_elo_stats(wins, draws, losses),
    }


def _elo_stats(wins, draws, losses):
    e = profile_elo_ci(wins, draws, losses)
    return {"elo": e["elo"], "elo_ci95_low": e["ci95_low"], "elo_ci95_high": e["ci95_high"], "elo_ci_method": e["method"]}


def pgn_of(rec: dict, tc_label: str, round_no: int) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "NovaZero Phase 13 Corrected Benchmark"
    game.headers["Site"] = "local CPU"
    game.headers["Round"] = str(round_no)
    game.headers["White"] = rec["white"]
    game.headers["Black"] = rec["black"]
    game.headers["Result"] = rec["result"]
    game.headers["TimeControl"] = tc_label
    game.headers["Termination"] = rec["termination"]
    if rec.get("initial_fen") and rec["initial_fen"] != START_FEN:
        game.headers["SetUp"] = "1"
        game.headers["FEN"] = rec["initial_fen"]
    node = game
    for uci in rec["opening"].split() + rec["moves"]:
        node = node.add_variation(chess.Move.from_uci(uci))
    return str(game) + "\n\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-cmd", required=True)
    ap.add_argument("--candidate-env", default="", help="K=V;K=V")
    ap.add_argument("--candidate-name", default="nz13")
    ap.add_argument("--candidate-option", action="append", default=[], help="NAME=VALUE (repeatable)")
    ap.add_argument("--opponent-cmd", required=True)
    ap.add_argument("--opponent-env", default="")
    ap.add_argument("--opponent-name", default="opponent")
    ap.add_argument("--opponent-option", action="append", default=[], help="NAME=VALUE (repeatable)")
    ap.add_argument("--tc", required=True)
    ap.add_argument("--opponent-tc", default="")
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--openings", default="default", help="default|maia50|phase13_100|path.json")
    ap.add_argument("--initial-fen", default=START_FEN)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pgn", default="")
    ap.add_argument("--transcript-dir", default="")
    ap.add_argument("--resume-jsonl", default="",
                    help="append each finished game as a JSON line and skip already recorded games on rerun")
    args = ap.parse_args(argv)

    def env_of(text):
        out = {}
        for part in filter(None, text.split(";")):
            k, _, v = part.partition("=")
            out[k] = v
        return out

    cand_opts = option_pairs(args.candidate_option)
    opp_opts = option_pairs(args.opponent_option)
    tc = parse_tc(args.tc)
    tc_opp = parse_tc(args.opponent_tc) if args.opponent_tc else None
    bank = opening_bank(args.openings)
    validate_openings(bank)
    rng = random.Random(args.seed)
    jobs = []
    gid = 0
    rounds = (args.games + 1) // 2
    order = list(range(len(bank)))
    for r in range(rounds):
        if r % len(bank) == 0:
            rng.shuffle(order)
        oi = order[r % len(bank)]
        op = bank[oi]
        for cw in (True, False):
            if gid >= args.games:
                break
            jobs.append({
                "game": gid, "opening_index": oi, "opening": op, "initial_fen": args.initial_fen,
                "candidate_white": cw, "tc": tc, "tc_opponent": tc_opp,
                "candidate_cmd": args.candidate_cmd.split(), "candidate_env": env_of(args.candidate_env),
                "candidate_name": args.candidate_name, "candidate_options": cand_opts,
                "opponent_cmd": args.opponent_cmd.split(), "opponent_env": env_of(args.opponent_env),
                "opponent_name": args.opponent_name, "opponent_options": opp_opts,
                "max_plies": args.max_plies,
                "transcript_dir": args.transcript_dir,
            })
            gid += 1

    config_fingerprint = hashlib.sha256(json.dumps({
        "protocol": PROTOCOL, "candidate": args.candidate_name, "opponent": args.opponent_name,
        "candidate_cmd": args.candidate_cmd, "opponent_cmd": args.opponent_cmd,
        "candidate_env": args.candidate_env, "opponent_env": args.opponent_env,
        "candidate_options": cand_opts, "opponent_options": opp_opts,
        "tc": tc, "tc_opp": tc_opp, "games": args.games, "seed": args.seed,
        "openings": args.openings, "max_plies": args.max_plies, "initial_fen": args.initial_fen,
        "bank_sha": hashlib.sha256(json.dumps(bank).encode()).hexdigest(),
    }, sort_keys=True, default=str).encode()).hexdigest()

    resume_path = Path(args.resume_jsonl) if args.resume_jsonl else None
    existing: dict[int, dict] = {}
    resume_fh = None
    if resume_path is not None:
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        if resume_path.exists() and resume_path.stat().st_size > 0:
            for line in resume_path.read_text().splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("_header"):
                    if item.get("config_fingerprint") != config_fingerprint:
                        raise SystemExit("resume jsonl belongs to a different match configuration")
                    continue
                existing[int(item["game"])] = item
        else:
            resume_fh = open(resume_path, "w")
            resume_fh.write(json.dumps({"_header": True, "config_fingerprint": config_fingerprint}) + "\n")
            resume_fh.flush()
        if resume_fh is None:
            resume_fh = open(resume_path, "a")

    pending = [j for j in jobs if j["game"] not in existing]
    t0 = time.perf_counter()
    try:
        if pending:
            ctx = mp.get_context("spawn")
            with ctx.Pool(args.workers) as pool:
                for rec in pool.imap_unordered(play_game, pending):
                    existing[int(rec["game"])] = rec
                    if resume_fh is not None:
                        resume_fh.write(json.dumps(rec) + "\n")
                        resume_fh.flush()
                        os.fsync(resume_fh.fileno())
                    print(f"game {rec['game']:3d} score={rec['score']} plies={rec['plies']:3d} "
                          f"{rec['termination']} wall={rec['wall_seconds']}s", flush=True)
    finally:
        if resume_fh is not None:
            resume_fh.close()
    records = [existing[g] for g in sorted(existing) if 0 <= g < args.games]
    records.sort(key=lambda r: r["game"])
    wins = sum(1 for r in records if r["score"] == 1.0)
    losses = sum(1 for r in records if r["score"] == 0.0)
    draws = len(records) - wins - losses
    elo_stats = _aggregate(records)
    by_color = {
        "white": _aggregate([r for r in records if r["candidate_white"]]),
        "black": _aggregate([r for r in records if not r["candidate_white"]]),
    }
    by_opening: dict[str, list[dict]] = {}
    for r in records:
        by_opening.setdefault(str(r["opening_index"]), []).append(r)
    per_opening = {k: _aggregate(v) for k, v in sorted(by_opening.items(), key=lambda kv: int(kv[0]))}
    if tc["kind"] == "nodes":
        tc_label = f"{tc['nodes']} nodes/move"
    elif tc["kind"] == "movetime":
        tc_label = f"{tc['movetime_ms']:g} ms/move"
    else:
        tc_label = f"{tc['initial_ms'] / 1000:g}+{tc['increment_ms'] / 1000:g}"
    meta0 = next((r["engine_meta"] for r in records
                  if r.get("engine_meta", {}).get("cand") and r.get("engine_meta", {}).get("opp")), {})
    summary = {
        "protocol": PROTOCOL,
        "candidate": args.candidate_name,
        "opponent": args.opponent_name,
        "candidate_cmd": args.candidate_cmd,
        "opponent_cmd": args.opponent_cmd,
        "candidate_options": [{"name": k, "value": v} for k, v in cand_opts],
        "opponent_options": [{"name": k, "value": v} for k, v in opp_opts],
        "time_control": args.tc,
        "opponent_time_control": args.opponent_tc or args.tc,
        "time_control_label": tc_label,
        "max_plies": args.max_plies,
        "openings_bank": args.openings,
        "openings_count": len(bank),
        "seed": args.seed,
        "initial_fen": args.initial_fen,
        "hardware": hardware_info(),
        "candidate_meta": meta0.get("cand", {}),
        "opponent_meta": meta0.get("opp", {}),
        "candidate_binary_sha256": meta0.get("cand", {}).get("binary_sha256", ""),
        "opponent_binary_sha256": meta0.get("opp", {}).get("binary_sha256", ""),
        "search_configuration": {"candidate": tc, "opponent": tc_opp or tc,
                                 "candidate_options": [{"name": k, "value": v} for k, v in cand_opts],
                                 "opponent_options": [{"name": k, "value": v} for k, v in opp_opts]},
        "games": len(records), "wins": wins, "draws": draws, "losses": losses,
        "score": elo_stats["score"],
        "elo": elo_stats["elo"],
        "elo_ci95_low": elo_stats["elo_ci95_low"],
        "elo_ci95_high": elo_stats["elo_ci95_high"],
        "elo_ci_method": elo_stats["elo_ci_method"],
        "draw_rate": elo_stats["draw_rate"],
        "forfeit_rate": elo_stats["forfeit_rate"],
        "candidate_forfeits": elo_stats["candidate_forfeits"],
        "opponent_forfeits": elo_stats["opponent_forfeits"],
        "candidate_illegal_moves": elo_stats["candidate_illegal_moves"],
        "opponent_illegal_moves": elo_stats["opponent_illegal_moves"],
        "overruns": elo_stats["overruns"],
        "overruns_candidate": elo_stats["overruns_candidate"],
        "overruns_opponent": elo_stats["overruns_opponent"],
        "candidate_mean_move_s": round(sum(r["candidate_mean_move_s"] for r in records) / max(len(records), 1), 4),
        "opponent_mean_move_s": round(sum(r["opponent_mean_move_s"] for r in records) / max(len(records), 1), 4),
        "by_color": by_color,
        "per_opening": per_opening,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "records": records,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    if args.pgn:
        Path(args.pgn).write_text("".join(pgn_of(r, tc_label, i + 1) for i, r in enumerate(records)))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("records", "per_opening", "by_color")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
