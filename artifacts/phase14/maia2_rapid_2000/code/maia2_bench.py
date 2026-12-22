"""Clock-aware benchmark runner: Phase 14 NNUE checkpoints vs Maia-2 Rapid 2000.

Maia-2 is executed in-process with the official maia2 0.11.0 inference code
(masked policy softmax, deterministic argmax, elo_self=elo_oppo=2000). Each
NovaZero candidate runs as a fresh Phase 14 UCI engine process with its
verified EvalFile (checked against the Python reference evaluator every game).
Both sides have a real 10+0 clock (600000 ms + 0 ms). NovaZero receives the
exact per-move command ``go wtime <w> btime <b> winc 0 binc 0``; the runner
enforces a clock-proportional soft budget via UCI ``stop`` and flags any move
that exceeds the remaining clock as a time forfeit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import queue
import subprocess
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn
import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "artifacts/phase14/maia2_rapid_2000"
ENGINE = ROOT / "experimental/phase14/engine/nz14"

STAGE_OPENINGS = {"smoke": 2, "screening": 10, "full": 100}

ROW_FIELDS = [
    "stage", "model_id", "model_provenance_class", "model_arch", "model_sha256",
    "nnue_path", "game_id", "opening_idx", "opening_name", "opening_family",
    "opening_plies", "opening_moves", "nova_color", "white", "black", "result",
    "score_nova", "termination", "winner", "plies", "nova_moves", "maia_moves",
    "duration_s", "white_time_used_ms", "black_time_used_ms",
    "nova_total_time_ms", "maia_total_time_ms", "nova_avg_move_ms",
    "maia_avg_move_ms", "nova_max_move_ms", "maia_max_move_ms",
    "time_forfeit_side", "illegal_move_side", "crash", "engine_eval_cp",
    "engine_expected_cp", "engine_identity_verified", "maia_model_sha256",
    "maia_self_elo", "maia_oppo_elo", "initial_ms", "increment_ms",
    "soft_fraction", "config_sha256", "opening_sha256", "record_seed",
    "date_utc", "notes",
]

MOVE_FIELDS = [
    "stage", "model_id", "game_id", "ply", "move_number", "color_to_move",
    "mover", "move", "elapsed_ms", "soft_budget_ms", "wtime_before_ms",
    "btime_before_ms", "wtime_after_ms", "btime_after_ms", "info_depth",
    "info_nodes", "info_score_cp", "info_mate", "maia_white_score",
    "maia_top_prob",
]


class UciEngine:
    def __init__(self, binary: Path):
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.q: queue.Queue = queue.Queue()
        self.err_q: queue.Queue = queue.Queue()
        self.stderr_lines: list[str] = []
        self._t_out = threading.Thread(target=self._reader, args=(self.proc.stdout, self.q), daemon=True)
        self._t_err = threading.Thread(target=self._reader, args=(self.proc.stderr, self.err_q), daemon=True)
        self._t_out.start()
        self._t_err.start()

    @staticmethod
    def _reader(pipe, q):
        try:
            for line in iter(pipe.readline, ""):
                q.put(line.rstrip("\n"))
        finally:
            q.put(None)

    def send(self, cmd: str):
        if self.proc.poll() is not None:
            raise RuntimeError(f"engine exited before command: {cmd}")
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=2)
        except Exception:
            pass
        try:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=2)
        except Exception:
            pass
        self._drain_stderr()

    def _drain_stderr(self):
        try:
            while True:
                self.stderr_lines.append(self.err_q.get_nowait())
        except queue.Empty:
            pass

    def read_until(self, predicate, timeout_s: float, keep_lines: bool = True):
        deadline = time.monotonic() + timeout_s
        lines = []
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return lines, False
            try:
                line = self.q.get(timeout=min(rem, 0.05))
            except queue.Empty:
                if self.proc.poll() is not None:
                    try:
                        line = self.q.get_nowait()
                    except queue.Empty:
                        return lines, False
                else:
                    continue
            if line is None:
                return lines, False
            if keep_lines:
                lines.append(line)
            if predicate(line):
                return lines, True

    def go_clock(self, wtime: int, btime: int, soft_ms: int, hard_ms: int):
        self.send(f"go wtime {int(wtime)} btime {int(btime)} winc 0 binc 0")
        start = time.perf_counter()
        stop_sent = False
        deadline = start + hard_ms / 1000.0
        info = {"depth": "", "nodes": "", "score_cp": "", "mate": ""}
        while True:
            now = time.perf_counter()
            if now >= deadline:
                self.proc.kill()
                self._drain_stderr()
                return None, info, "timeout", (now - start) * 1000.0
            if not stop_sent and (now - start) * 1000.0 >= soft_ms:
                try:
                    self.send("stop")
                except Exception:
                    pass
                stop_sent = True
            try:
                line = self.q.get(timeout=0.005)
            except queue.Empty:
                if self.proc.poll() is not None:
                    try:
                        line = self.q.get_nowait()
                    except queue.Empty:
                        self._drain_stderr()
                        return None, info, "crash", (time.perf_counter() - start) * 1000.0
                else:
                    continue
            if line is None:
                self._drain_stderr()
                return None, info, "crash", (time.perf_counter() - start) * 1000.0
            if line.startswith("bestmove"):
                return line, info, "ok", (time.perf_counter() - start) * 1000.0
            if line.startswith("info"):
                toks = line.split()
                for i, tk in enumerate(toks):
                    if tk == "depth" and i + 1 < len(toks):
                        info["depth"] = toks[i + 1]
                    elif tk == "nodes" and i + 1 < len(toks):
                        info["nodes"] = toks[i + 1]
                    elif tk == "score" and i + 2 < len(toks):
                        if toks[i + 1] == "cp":
                            info["score_cp"] = toks[i + 2]
                        elif toks[i + 1] == "mate":
                            info["mate"] = toks[i + 2]


def start_engine_verified(nnue_path: Path, expected_cp: int, verify_fen: str):
    eng = UciEngine(ENGINE)
    eng.send("uci")
    _, ok = eng.read_until(lambda l: l.strip() == "uciok", 10)
    if not ok:
        eng.close()
        raise RuntimeError("uci handshake failed")
    eng.send(f"setoption name EvalFile value {nnue_path.resolve()}")
    eng.send("setoption name Hash value 64")
    eng.send("isready")
    _, ok = eng.read_until(lambda l: l.strip() == "readyok", 10)
    if not ok:
        eng.close()
        raise RuntimeError("isready after EvalFile failed")
    eng.send(f"position fen {verify_fen}")
    eng.send("eval")
    lines, ok = eng.read_until(lambda l: l.startswith("NNUE eval"), 5)
    if not ok:
        eng.close()
        raise RuntimeError("engine eval probe failed")
    eval_cp = None
    for l in lines:
        if l.startswith("NNUE eval"):
            eval_cp = int(l.split()[2])
    if eval_cp is None or abs(eval_cp - int(expected_cp)) > 1:
        eng.close()
        raise RuntimeError(f"engine identity mismatch: got {eval_cp}, expected {expected_cp}")
    eng.send("ucinewgame")
    eng.send("isready")
    _, ok = eng.read_until(lambda l: l.strip() == "readyok", 10)
    if not ok:
        eng.close()
        raise RuntimeError("isready after ucinewgame failed")
    return eng, eval_cp


# ---- worker globals (one Maia-2 load per worker process) ----
_W = {}


def worker_init(maia_dir: str, maia_sha: str):
    # Loaded once in the main process and shared read-only across game threads.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import contextlib
    import io

    import torch

    torch.set_num_threads(1)
    h = hashlib.sha256()
    p = Path(maia_dir) / "rapid_model.pt"
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != maia_sha:
        raise RuntimeError("Maia-2 model hash mismatch in worker")
    from maia2 import inference
    from maia2 import model as maia_model_pkg

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        net = maia_model_pkg.from_pretrained(type="rapid", device="cpu", save_root=maia_dir)
    net.eval()
    _W["maia"] = net
    _W["prepared"] = inference.prepare()
    _W["inference"] = inference
    _W["maia_sha"] = maia_sha


def _build_pgn(board, headers: dict) -> str:
    game = chess.pgn.Game()
    for k, v in headers.items():
        game.headers[k] = str(v)
    node = game
    for mv in board.move_stack:
        node = node.add_variation(mv)
    return str(game)


def play_game(task: dict) -> dict:
    """Play one paired-opening game and return result row, move log, PGN."""
    opening = task["opening"]
    nova_color = task["nova_color"]
    stage = task["stage"]
    model_id = task["model_id"]
    config = task["config"]
    initial_ms = int(config["initial_ms"])
    increments_ms = int(config["increment_ms"])
    soft_fraction = float(config["soft_fraction"])
    soft_min_ms = int(config["soft_min_ms"])
    max_plies = int(config["max_plies"])
    verify_fen = config["verify_fen"]
    maia_self = int(config["maia_self_elo"])
    maia_oppo = int(config["maia_oppo_elo"])

    nnue_path = ROOT / task["nnue_path"]
    expected_cp = int(task["expected_cp"])
    eng, engine_eval_cp = start_engine_verified(nnue_path, expected_cp, verify_fen)

    board = chess.Board()
    for m in opening["moves"]:
        board.push(chess.Move.from_uci(m))
    moves_uci = list(opening["moves"])
    clocks = {"white": initial_ms, "black": initial_ms}
    move_logs = []
    nova_move_ms = []
    maia_move_ms = []
    termination = None
    score_nova = None
    result = None
    time_forfeit_side = ""
    illegal_side = ""
    crash = False
    notes = ""
    game_start = time.perf_counter()

    inference = _W["inference"]
    maia = _W["maia"]
    prepared = _W["prepared"]
    maia_sha = _W["maia_sha"]

    try:
        while True:
            if len(moves_uci) >= max_plies:
                termination = "max_plies_adjudicated_draw"
                result = "1/2-1/2"
                score_nova = 0.5
                break
            outcome = board.outcome(claim_draw=False)
            if outcome is not None:
                termination = outcome.termination.name.lower()
                result = outcome.result()
                if result == "1-0":
                    score_nova = 1.0 if nova_color == "white" else 0.0
                elif result == "0-1":
                    score_nova = 0.0 if nova_color == "white" else 1.0
                else:
                    score_nova = 0.5
                break

            turn = "white" if board.turn == chess.WHITE else "black"
            mover = "nova" if turn == nova_color else "maia2"
            remaining = clocks[turn]
            if remaining <= 0:
                time_forfeit_side = mover
                termination = f"{mover}_time_forfeit"
                score_nova = 0.0 if mover == "nova" else 1.0
                if nova_color == "white":
                    result = "0-1" if mover == "nova" else "1-0"
                else:
                    result = "1-0" if mover == "nova" else "0-1"
                break

            w_before, b_before = clocks["white"], clocks["black"]
            ply = len(moves_uci) + 1
            move_number = (ply + 1) // 2
            log_row = {
                "stage": stage, "model_id": model_id, "game_id": task["game_id"],
                "ply": ply, "move_number": move_number, "color_to_move": turn,
                "mover": mover, "move": "", "elapsed_ms": 0, "soft_budget_ms": "",
                "wtime_before_ms": w_before, "btime_before_ms": b_before,
                "wtime_after_ms": "", "btime_after_ms": "", "info_depth": "",
                "info_nodes": "", "info_score_cp": "", "info_mate": "",
                "maia_white_score": "", "maia_top_prob": "",
            }

            if mover == "nova":
                soft_ms = max(soft_min_ms, int(remaining * soft_fraction))
                log_row["soft_budget_ms"] = soft_ms
                pos_cmd = "position startpos"
                if moves_uci:
                    pos_cmd += " moves " + " ".join(moves_uci)
                eng.send(pos_cmd)
                best_line, info, status, elapsed = eng.go_clock(
                    clocks["white"], clocks["black"], soft_ms, remaining
                )
                elapsed_ms = int(round(elapsed))
                log_row["elapsed_ms"] = elapsed_ms
                log_row["info_depth"] = info["depth"]
                log_row["info_nodes"] = info["nodes"]
                log_row["info_score_cp"] = info["score_cp"]
                log_row["info_mate"] = info["mate"]
                if status == "timeout" or elapsed_ms >= remaining:
                    clocks[turn] = 0
                    log_row["wtime_after_ms"], log_row["btime_after_ms"] = clocks["white"], clocks["black"]
                    move_logs.append(log_row)
                    time_forfeit_side = "nova"
                    termination = "nova_time_forfeit"
                    score_nova = 0.0
                    result = "0-1" if nova_color == "white" else "1-0"
                    crash = status == "timeout"
                    break
                if status == "crash" or not best_line:
                    clocks[turn] = max(0, remaining - elapsed_ms)
                    log_row["wtime_after_ms"], log_row["btime_after_ms"] = clocks["white"], clocks["black"]
                    move_logs.append(log_row)
                    crash = True
                    termination = "nova_crash"
                    score_nova = 0.0
                    result = "0-1" if nova_color == "white" else "1-0"
                    notes = "engine crashed during move"
                    break
                toks = best_line.split()
                move_str = toks[1] if len(toks) > 1 else ""
                log_row["move"] = move_str
                try:
                    mv = chess.Move.from_uci(move_str)
                except Exception:
                    mv = None
                if mv is None or mv not in board.legal_moves:
                    clocks[turn] = max(0, remaining - elapsed_ms)
                    log_row["wtime_after_ms"], log_row["btime_after_ms"] = clocks["white"], clocks["black"]
                    move_logs.append(log_row)
                    illegal_side = "nova"
                    termination = "nova_illegal_move"
                    score_nova = 0.0
                    result = "0-1" if nova_color == "white" else "1-0"
                    notes = f"illegal bestmove {move_str!r}"
                    break
                clocks[turn] = remaining - elapsed_ms
                log_row["wtime_after_ms"], log_row["btime_after_ms"] = clocks["white"], clocks["black"]
                nova_move_ms.append(elapsed_ms)
            else:
                fen = board.fen()
                t0 = time.perf_counter()
                try:
                    move_probs, white_score = inference.inference_each(
                        maia, prepared, fen, maia_self, maia_oppo
                    )
                    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
                    # official dict is ordered by unrounded model probability descending
                    move_str = next(iter(move_probs))
                    top_prob = move_probs[move_str]
                except Exception as exc:
                    elapsed_err = int(round((time.perf_counter() - t0) * 1000.0))
                    clocks[turn] = max(0, remaining - elapsed_err)
                    termination = "maia_error"
                    notes = f"maia2 inference error: {exc!r}"
                    result = "0-1" if nova_color == "white" else "1-0"
                    score_nova = 0.0
                    log_row["wtime_after_ms"], log_row["btime_after_ms"] = clocks["white"], clocks["black"]
                    move_logs.append(log_row)
                    break
                log_row["elapsed_ms"] = elapsed_ms
                log_row["move"] = move_str
                log_row["maia_white_score"] = white_score
                log_row["maia_top_prob"] = top_prob
                if elapsed_ms >= remaining:
                    clocks[turn] = 0
                    log_row["wtime_after_ms"], log_row["btime_after_ms"] = clocks["white"], clocks["black"]
                    move_logs.append(log_row)
                    time_forfeit_side = "maia2"
                    termination = "maia2_time_forfeit"
                    score_nova = 1.0
                    result = "1-0" if nova_color == "white" else "0-1"
                    break
                try:
                    mv = chess.Move.from_uci(move_str)
                except Exception:
                    mv = None
                if mv is None or mv not in board.legal_moves:
                    clocks[turn] = remaining - elapsed_ms
                    log_row["wtime_after_ms"], log_row["btime_after_ms"] = clocks["white"], clocks["black"]
                    move_logs.append(log_row)
                    illegal_side = "maia2"
                    termination = "maia2_illegal_move"
                    score_nova = 1.0
                    result = "1-0" if nova_color == "white" else "0-1"
                    notes = f"maia2 illegal move {move_str!r}"
                    break
                clocks[turn] = remaining - elapsed_ms
                log_row["wtime_after_ms"], log_row["btime_after_ms"] = clocks["white"], clocks["black"]
                maia_move_ms.append(elapsed_ms)

            board.push(mv)
            moves_uci.append(mv.uci())
            move_logs.append(log_row)
    finally:
        eng.close()

    if termination is None:
        outcome = board.outcome(claim_draw=False)
        if outcome is not None:
            termination = outcome.termination.name.lower()
            result = outcome.result()
            if result == "1-0":
                score_nova = 1.0 if nova_color == "white" else 0.0
            elif result == "0-1":
                score_nova = 0.0 if nova_color == "white" else 1.0
            else:
                score_nova = 0.5
        else:
            termination = "harness_error"
            result = "1/2-1/2"
            score_nova = 0.5
            notes = "no termination detected"
    duration_s = round(time.perf_counter() - game_start, 3)
    white_used = initial_ms - clocks["white"]
    black_used = initial_ms - clocks["black"]
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    date_pgn = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    winner = "NovaZero" if score_nova == 1.0 else ("Maia2" if score_nova == 0.0 else "Draw")
    white_name = f"NovaZero {model_id}" if nova_color == "white" else "Maia-2 Rapid (elo 2000)"
    black_name = "Maia-2 Rapid (elo 2000)" if nova_color == "white" else f"NovaZero {model_id}"
    headers = OrderedDict([
        ("Event", "NovaZero Phase14 vs Maia-2 Rapid 2000"),
        ("Site", "ML AI Code benchmark"),
        ("Date", date_pgn),
        ("Round", task["game_id"]),
        ("White", white_name),
        ("Black", black_name),
        ("Result", result),
        ("TimeControl", "600+0"),
        ("Termination", termination),
        ("OpeningIndex", opening["index"]),
        ("OpeningName", opening["name"]),
        ("OpeningFamily", opening["family"]),
        ("NovaColor", nova_color),
        ("ModelID", model_id),
        ("ModelSHA256", task["model_sha256"]),
        ("ModelProvenance", task["provenance_class"]),
        ("Maia2Model", "Maia-2 Rapid"),
        ("Maia2SHA256", maia_sha),
        ("Maia2SelfElo", maia_self),
        ("Maia2OppoElo", maia_oppo),
        ("EngineEvalProbe", engine_eval_cp),
    ])
    pgn = _build_pgn(board, headers)
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else 0.0
    mx = lambda xs: max(xs) if xs else 0
    row = {
        "stage": stage,
        "model_id": model_id,
        "model_provenance_class": task["provenance_class"],
        "model_arch": task["arch"],
        "model_sha256": task["model_sha256"],
        "nnue_path": task["nnue_path"],
        "game_id": task["game_id"],
        "opening_idx": opening["index"],
        "opening_name": opening["name"],
        "opening_family": opening["family"],
        "opening_plies": len(opening["moves"]),
        "opening_moves": " ".join(opening["moves"]),
        "nova_color": nova_color,
        "white": white_name,
        "black": black_name,
        "result": result,
        "score_nova": score_nova,
        "termination": termination,
        "winner": winner,
        "plies": len(board.move_stack),
        "nova_moves": len(nova_move_ms),
        "maia_moves": len(maia_move_ms),
        "duration_s": duration_s,
        "white_time_used_ms": white_used,
        "black_time_used_ms": black_used,
        "nova_total_time_ms": sum(nova_move_ms),
        "maia_total_time_ms": sum(maia_move_ms),
        "nova_avg_move_ms": mean(nova_move_ms),
        "maia_avg_move_ms": mean(maia_move_ms),
        "nova_max_move_ms": mx(nova_move_ms),
        "maia_max_move_ms": mx(maia_move_ms),
        "time_forfeit_side": time_forfeit_side,
        "illegal_move_side": illegal_side,
        "crash": int(crash),
        "engine_eval_cp": engine_eval_cp,
        "engine_expected_cp": expected_cp,
        "engine_identity_verified": int(abs(engine_eval_cp - expected_cp) <= 1),
        "maia_model_sha256": maia_sha,
        "maia_self_elo": maia_self,
        "maia_oppo_elo": maia_oppo,
        "initial_ms": initial_ms,
        "increment_ms": increments_ms,
        "soft_fraction": soft_fraction,
        "config_sha256": task["config_sha256"],
        "opening_sha256": task["opening_sha256"],
        "record_seed": config["record_seed"],
        "date_utc": now_utc,
        "notes": notes,
    }
    return {"row": row, "move_logs": move_logs, "pgn": pgn, "game_id": task["game_id"], "model_id": model_id}


def write_csv_atomic(path: Path, fields: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def load_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGE_OPENINGS))
    ap.add_argument("--models", default="all", help="comma-separated model_ids or all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fresh", action="store_true", help="ignore existing stage rows")
    args = ap.parse_args(argv)

    cfg_path = OUT / "CONFIG.yaml"
    config_bytes = cfg_path.read_bytes()
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    config = yaml.safe_load(config_bytes)
    inventory = load_csv(OUT / "MODEL_INVENTORY.csv")
    inv_by_id = {r["model_id"]: r for r in inventory}
    if args.models == "all":
        model_ids = [r["model_id"] for r in inventory if r["evaluable"] in ("True", "true", "1", True)]
    else:
        model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    openings = json.loads((OUT / "openings/openings_100.json").read_text())
    opening_sha = config["protocol"]["openings_sha256"]
    n_open = STAGE_OPENINGS[args.stage]
    stage_dir = OUT / args.stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    raw_path = OUT / "raw" / f"{args.stage}_results.csv"
    move_path = OUT / "logs" / f"per_move_clocks_{args.stage}.csv"
    game_log_path = OUT / "logs" / f"per_game_logs_{args.stage}.jsonl"
    verify_log_path = OUT / "logs" / f"engine_game_verification_{args.stage}.jsonl"

    existing_rows = [] if args.fresh else load_csv(raw_path)
    for r in existing_rows:
        if r.get("config_sha256") != config_sha:
            raise SystemExit(
                f"existing {raw_path} was produced with config {r.get('config_sha256')[:12]}, "
                f"current {config_sha[:12]}; archive it before rerunning"
            )
        if r.get("opening_sha256") != opening_sha:
            raise SystemExit("existing rows use a different opening suite; archive before rerunning")
    done_ids = {r["game_id"] for r in existing_rows}

    tasks = []
    for mid in model_ids:
        if mid not in inv_by_id:
            raise SystemExit(f"unknown model_id {mid}")
        inv = inv_by_id[mid]
        if inv["evaluable"] not in ("True", "true", "1", True):
            raise SystemExit(f"model {mid} is not evaluable/verified: {inv.get('compatibility_limitations')}")
        for op in openings[:n_open]:
            for nova_color in ("white", "black"):
                gid = f"{mid}__o{op['index']:03d}__nova_{nova_color}"
                if gid in done_ids:
                    continue
                tasks.append({
                    "stage": args.stage,
                    "model_id": mid,
                    "model_sha256": inv["sha256"],
                    "nnue_path": inv["nnue_path"],
                    "expected_cp": int(round(float(inv["python_eval_cp"]))),
                    "provenance_class": inv["provenance_class"],
                    "arch": inv["arch"],
                    "game_id": gid,
                    "opening": op,
                    "nova_color": nova_color,
                    "config_sha256": config_sha,
                    "opening_sha256": opening_sha,
                    "config": {
                        "initial_ms": config["time_control"]["initial_ms"],
                        "increment_ms": config["time_control"]["increment_ms"],
                        "soft_fraction": config["time_control"]["soft_fraction"],
                        "soft_min_ms": config["time_control"]["soft_min_ms"],
                        "max_plies": config["protocol"]["max_plies"],
                        "verify_fen": config["engine"]["identity_verification"]["fen"],
                        "maia_self_elo": config["maia2"]["elo_self"],
                        "maia_oppo_elo": config["maia2"]["elo_oppo"],
                        "record_seed": config["protocol"]["record_seed"],
                    },
                })

    print(
        f"stage={args.stage} models={len(model_ids)} openings={n_open} "
        f"expected_games={len(model_ids) * n_open * 2} existing={len(existing_rows)} "
        f"to_play={len(tasks)} workers={args.workers} config={config_sha[:12]}",
        flush=True,
    )
    if not tasks:
        print("nothing to play", flush=True)
        return 0

    maia_dir = str(OUT / "models")
    maia_sha = config["maia2"]["sha256"]
    new_rows = []
    new_move_logs = []
    pgn_handles = {}
    worker_init(maia_dir, maia_sha)
    try:
        with open(game_log_path, "a") as game_log, open(verify_log_path, "a") as verify_log:
            t_start = time.time()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(play_game, t) for t in tasks]
                for i, fut in enumerate(as_completed(futures), 1):
                    res = fut.result()
                    row = res["row"]
                    new_rows.append(row)
                    new_move_logs.extend(res["move_logs"])
                    game_log.write(json.dumps(row, sort_keys=True) + "\n")
                    game_log.flush()
                    verify_log.write(json.dumps({
                        "stage": args.stage, "game_id": row["game_id"], "model_id": row["model_id"],
                        "nnue_path": row["nnue_path"], "model_sha256": row["model_sha256"],
                        "engine_eval_cp": row["engine_eval_cp"], "expected_cp": row["engine_expected_cp"],
                        "verified": bool(row["engine_identity_verified"]),
                        "maia_model_sha256": row["maia_model_sha256"],
                    }) + "\n")
                    verify_log.flush()
                    mpath = OUT / "pgn" / f"{args.stage}_{row['model_id']}.pgn"
                    if row["model_id"] not in pgn_handles:
                        pgn_handles[row["model_id"]] = open(mpath, "a")
                        pgn_handles[row["model_id"]].write("\n")
                    pgn_handles[row["model_id"]].write(res["pgn"] + "\n\n")
                    pgn_handles[row["model_id"]].flush()
                    if i % 10 == 0 or i == len(tasks):
                        el = time.time() - t_start
                        print(
                            f"[{args.stage}] {i}/{len(tasks)} games, {el:.1f}s elapsed, "
                            f"{el / i:.1f}s/game, last={row['game_id']} {row['result']} {row['termination']}",
                            flush=True,
                        )
    finally:
        for fh in pgn_handles.values():
            fh.close()

    all_rows = existing_rows + new_rows
    all_rows.sort(key=lambda r: (r["model_id"], int(r["opening_idx"]), r["nova_color"]))
    write_csv_atomic(raw_path, ROW_FIELDS, all_rows)
    existing_moves = load_csv(move_path)
    all_moves = existing_moves + new_move_logs
    all_moves.sort(key=lambda r: (r["model_id"], r["game_id"], int(r["ply"])))
    write_csv_atomic(move_path, MOVE_FIELDS, all_moves)
    by_model = {}
    for r in new_rows:
        by_model.setdefault(r["model_id"], []).append(r)
    for mid in sorted(by_model):
        rs = by_model[mid]
        pts = sum(float(r["score_nova"]) for r in rs)
        print(f"  {mid}: {len(rs)} games, score {pts}/{len(rs)} ({100 * pts / len(rs):.1f}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
