"""NovaZero vs Maia progress benchmark.

Runs one NovaZero build against the official Maia models (1100-1500), which are
Leela-style neural nets executed with lc0 in pure policy mode (`go nodes 1`,
search disabled), exactly as documented by CSSLab:
https://github.com/CSSLab/maia-chess#how-to-run-maia

Maia is an external measurement instrument only. Nothing in this script feeds
Maia moves, weights, or outputs back into any NovaZero training artifact.

Protocol (see MAIA_BENCHMARK_PROTOCOL.md):
- Fixed opening bank (openings.py), game i uses bank[i % N]; NovaZero plays the
  white side of the line in the first N games and the black side in the second
  N, so the same versions are always compared on identical positions+colors.
- NovaZero: fixed movetime per move (default 100 ms). Maia: `go nodes 1`.
- Equal White/Black counts, deterministic engine seeds where applicable.
- Every game is written to MAIA_MATCH_RESULTS.csv and the shared PGN.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.pgn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmarks" / "maia"))
from openings import OPENING_BANK  # noqa: E402

RESULTS_HEADER = [
    "series", "novazero_version", "checkpoint_sha256", "maia_level",
    "game", "opening", "nova_color", "white", "black", "result",
    "score_nova", "termination", "plies", "nova_mean_move_ms",
    "nova_max_move_ms", "nova_illegal_moves", "nova_forfeit",
    "maia_illegal_moves", "maia_forfeit", "date_utc",
]


def sha256_file(path: Path) -> str:
    h = hashlib_sha256(path)
    return h


def hashlib_sha256(path: Path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class UciEngine:
    """Minimal UCI client with deadline-based reads."""

    def __init__(self, argv, name, cwd=REPO, options=None, startup_timeout=120,
                 env=None):
        self.name = name
        proc_env = None
        if env:
            proc_env = os.environ.copy()
            proc_env.update({str(k): str(v) for k, v in env.items()})
        self.proc = subprocess.Popen(
            argv, cwd=str(cwd), text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=1, env=proc_env,
        )
        self._send("uci")
        deadline = time.time() + startup_timeout
        seen = {}
        while True:
            line = self._recv(deadline)
            if line is None:
                raise RuntimeError(f"{name}: uci handshake failed")
            if line.startswith("option name "):
                parts = line.split()
                seen[parts[2]] = True
            if line.strip() == "uciok":
                break
        self.supported = seen
        for key, value in (options or {}).items():
            self._send(f"setoption name {key} value {value}")
        self._send("isready")
        if self._recv(time.time() + startup_timeout) != "readyok":
            raise RuntimeError(f"{name}: engine not ready")

    def _send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _recv(self, deadline):
        import os
        import selectors
        sel = getattr(self, "_sel", None)
        if sel is None:
            # raw, unbuffered line reader: buffered readline() would drain
            # several lines from the OS pipe into Python's buffer, making a
            # subsequent select() on the fd hang even though data is buffered.
            self._buf = b""
            fd = self.proc.stdout.fileno()
            os.set_blocking(fd, False)
            sel = self._sel = selectors.DefaultSelector()
            sel.register(fd, selectors.EVENT_READ)
        while True:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                line = self._buf[:idx].decode(errors="replace").strip()
                self._buf = self._buf[idx + 1:]
                return line
            remaining = deadline - time.time()
            if remaining <= 0:
                return None
            for key, _ in sel.select(remaining):
                chunk = os.read(key.fd, 65536)
                if chunk == b"":
                    raise RuntimeError(f"{self.name}: engine exited")
                self._buf += chunk
                break
            else:
                continue

    def new_game(self):
        self._send("ucinewgame")
        self._send("isready")
        self._recv(time.time() + 120)

    def go(self, fen, moves, movetime_ms=None, nodes=None, timeout_s=90):
        # all benchmark games start from the initial position, so the UCI
        # position is startpos + full move history (never fen+moves, which
        # would double-apply the history)
        cmd = "position startpos"
        if moves:
            cmd += " moves " + " ".join(moves)
        self._send(cmd)
        if movetime_ms is not None:
            self._send(f"go movetime {int(movetime_ms)}")
        elif nodes is not None:
            self._send(f"go nodes {int(nodes)}")
        else:
            raise ValueError("need movetime or nodes")
        deadline = time.time() + timeout_s
        while True:
            line = self._recv(deadline)
            if line is None:
                raise TimeoutError(f"{self.name}: no bestmove in {timeout_s}s")
            if line.startswith("bestmove"):
                return line.split()[1]

    def quit(self):
        try:
            self._send("quit")
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def elo_from_score(score: float, n: int):
    """Elo difference vs opponent and CI95 half-width from a match score."""
    if n == 0:
        return 0.0, 0.0
    p = score / n
    p = min(max(p, 1.0 / (2 * n)), 1.0 - 1.0 / (2 * n))
    elo = -400.0 * math.log10(1.0 / p - 1.0)
    sigma = math.sqrt(p * (1.0 - p) / n)
    # d(elo)/dp = 400/(ln10) * 1/(p(1-p))
    dsigma = 400.0 / math.log(10) * sigma / (p * (1.0 - p))
    return elo, 1.96 * dsigma


def play_game(nova, maia, opening_moves, nova_white, max_plies, movetime_ms):
    board = chess.Board()
    moves = []
    for u in opening_moves:
        board.push_uci(u)
        moves.append(u)
    nova_times = []
    stats = {"nova_illegal": 0, "maia_illegal": 0, "nova_forfeit": False,
             "maia_forfeit": False, "termination": "natural", "result": None}

    def forfeit(loser):
        stats["result"] = "0-1" if loser == "white" else "1-0"
        stats["termination"] = "forfeit"
        if loser == ("white" if nova_white else "black"):
            stats["nova_forfeit"] = True
        else:
            stats["maia_forfeit"] = True

    while not board.is_game_over(claim_draw=False):
        if len(moves) >= max_plies:
            stats["termination"] = "max_plies_draw"
            stats["result"] = "1/2-1/2"
            break
        whites_turn = board.turn == chess.WHITE
        nova_to_move = (nova_white and whites_turn) or \
                       ((not nova_white) and (not whites_turn))
        if nova_to_move:
            t0 = time.time()
            try:
                best = nova.go(board.fen(), moves, movetime_ms=movetime_ms)
            except (TimeoutError, RuntimeError, OSError):
                forfeit("white" if whites_turn else "black")
                stats["termination"] = "nova_failure"
                break
            nova_times.append((time.time() - t0) * 1000.0)
        else:
            try:
                best = maia.go(board.fen(), moves, nodes=1)
            except (TimeoutError, RuntimeError, OSError):
                forfeit("white" if whites_turn else "black")
                stats["termination"] = "maia_failure"
                break
        try:
            mv = chess.Move.from_uci(best)
            if mv not in board.legal_moves:
                raise ValueError("illegal")
        except (ValueError, TypeError):
            if nova_to_move:
                stats["nova_illegal"] += 1
                forfeit("white" if whites_turn else "black")
                stats["termination"] = "nova_illegal_move"
            else:
                stats["maia_illegal"] += 1
                forfeit("white" if whites_turn else "black")
                stats["termination"] = "maia_illegal_move"
            break
        board.push(mv)
        moves.append(best)

    if stats["result"] is None:
        outcome = board.outcome(claim_draw=False)
        assert outcome is not None
        stats["result"] = outcome.result()
        if outcome.termination.name == "SEVENTYFIVE_MOVES" or \
           (board.is_insufficient_material() if outcome.termination.name
            in ("STALEMATE", "INSUFFICIENT_MATERIAL") else False):
            stats["termination"] = "draw_rule" if outcome.result() == "1/2-1/2" \
                else stats["termination"]

    score_nova = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[stats["result"]]
    if not nova_white:
        score_nova = 1.0 - score_nova
    return {
        "result": stats["result"], "score_nova": score_nova,
        "termination": stats["termination"], "plies": len(moves),
        "nova_mean_move_ms": round(sum(nova_times) / len(nova_times), 1)
        if nova_times else 0.0,
        "nova_max_move_ms": round(max(nova_times), 1) if nova_times else 0.0,
        "nova_illegal_moves": stats["nova_illegal"],
        "maia_illegal_moves": stats["maia_illegal"],
        "nova_forfeit": stats["nova_forfeit"],
        "maia_forfeit": stats["maia_forfeit"],
        "moves": moves,
    }


def start_engines(nova_argv, nova_options, maia_lc0, maia_weights, nova_env=None):
    nova = UciEngine(nova_argv, nova_argv[-1], options=nova_options, env=nova_env)
    maia = UciEngine([str(maia_lc0), f"--weights={maia_weights}"],
                     Path(maia_weights).stem,
                     options={"Threads": "1", "Temperature": "0",
                              "TempDecayMoves": "0", "TempEndgame": "0"})
    return nova, maia


def run_level(series, version, checkpoint_sha, level, games, movetime_ms,
              max_plies, nova_argv, nova_options, maia_lc0, weights_dir,
              results_path, pgn_path, seed, nova_env=None):
    weights = weights_dir / f"maia-{level}.pb.gz"
    rng = random.Random(seed + level)
    rows, pgn_games = [], []
    agg = {"games": 0, "wins": 0, "draws": 0, "losses": 0, "w_games": 0,
           "w_score": 0.0, "b_games": 0, "b_score": 0.0, "nova_ms": [],
           "per_opening": {}}
    nova = maia = None
    try:
        nova, maia = start_engines(nova_argv, nova_options, maia_lc0, weights,
                                   nova_env=nova_env)
        for i in range(games):
            bank_idx = i % len(OPENING_BANK)
            opening = OPENING_BANK[bank_idx]
            # first half of the games: NovaZero plays the white side of the line;
            # second half: black side. Identical for every version => paired.
            nova_white = (i // len(OPENING_BANK)) % 2 == 0
            nova.new_game()
            maia.new_game()
            try:
                game = play_game(nova, maia, opening, nova_white, max_plies,
                                 movetime_ms)
            except Exception:
                # engine died mid-game: restart both, count a NovaZero forfeit
                for e in (nova, maia):
                    try:
                        e.quit()
                    except Exception:
                        pass
                nova, maia = start_engines(nova_argv, nova_options, maia_lc0,
                                           weights, nova_env=nova_env)
                game = {"result": "0-1" if nova_white else "1-0",
                        "score_nova": 0.0, "termination": "nova_failure",
                        "plies": len(opening), "nova_mean_move_ms": 0.0,
                        "nova_max_move_ms": 0.0, "nova_illegal_moves": 0,
                        "maia_illegal_moves": 0, "nova_forfeit": True,
                        "maia_forfeit": False, "moves": list(opening)}
            white_name = (Path(nova_argv[-1]).name if nova_white
                          else f"maia-{level}")
            black_name = (f"maia-{level}" if nova_white
                          else Path(nova_argv[-1]).name)
            row = {
                "series": series, "novazero_version": version,
                "checkpoint_sha256": checkpoint_sha, "maia_level": level,
                "game": i + 1, "opening": " ".join(opening),
                "nova_color": "white" if nova_white else "black",
                "white": white_name, "black": black_name,
                "result": game["result"],
                "score_nova": game["score_nova"],
                "termination": game["termination"], "plies": game["plies"],
                "nova_mean_move_ms": game["nova_mean_move_ms"],
                "nova_max_move_ms": game["nova_max_move_ms"],
                "nova_illegal_moves": game["nova_illegal_moves"],
                "nova_forfeit": game["nova_forfeit"],
                "maia_illegal_moves": game["maia_illegal_moves"],
                "maia_forfeit": game["maia_forfeit"],
                "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                          time.gmtime()),
            }
            rows.append(row)
            agg["games"] += 1
            agg["wins"] += game["score_nova"] == 1.0
            agg["draws"] += game["score_nova"] == 0.5
            agg["losses"] += game["score_nova"] == 0.0
            if nova_white:
                agg["w_games"] += 1
                agg["w_score"] += game["score_nova"]
            else:
                agg["b_games"] += 1
                agg["b_score"] += game["score_nova"]
            agg["nova_ms"].append(game["nova_mean_move_ms"])
            agg["per_opening"].setdefault(bank_idx, []).append(
                game["score_nova"])
            pgn = chess.pgn.Game()
            pgn.headers["Event"] = f"NovaZero Maia progress benchmark ({series})"
            pgn.headers["Site"] = "local"
            pgn.headers["Date"] = time.strftime("%Y.%m.%d", time.gmtime())
            pgn.headers["White"] = white_name
            pgn.headers["Black"] = black_name
            pgn.headers["Result"] = game["result"]
            pgn.headers["MaiaLevel"] = str(level)
            pgn.headers["NovaZeroVersion"] = version
            pgn.headers["OpeningLine"] = str(bank_idx)
            node = pgn
            b = chess.Board()
            for u in game["moves"]:
                node = node.add_variation(chess.Move.from_uci(u))
                b.push_uci(u)
            pgn_games.append(pgn)
            with open(results_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=RESULTS_HEADER).writerow(row)
            with open(pgn_path, "a") as f:
                print(pgn, file=f, end="\n\n")
            print(f"[{series} maia-{level} game {i+1}/{games}] "
                  f"{game['result']} ({'W' if nova_white else 'B'}) "
                  f"{game['termination']} plies={game['plies']} "
                  f"score_nova={game['score_nova']}", flush=True)
    finally:
        for e in (nova, maia):
            if e is not None:
                e.quit()
    n = agg["games"]
    score = agg["wins"] + 0.5 * agg["draws"]
    elo, ci = elo_from_score(score, n)
    summary = {
        "series": series, "novazero_version": version,
        "checkpoint_sha256": checkpoint_sha, "maia_level": level,
        "games": n, "wins": agg["wins"], "draws": agg["draws"],
        "losses": agg["losses"], "score": round(score, 1),
        "score_pct": round(100.0 * score / n, 2) if n else 0.0,
        "elo_estimate": round(elo, 1), "elo_ci95_halfwidth": round(ci, 1),
        "elo_ci95_low": round(elo - ci, 1), "elo_ci95_high": round(elo + ci, 1),
        "white_games": agg["w_games"],
        "white_score_pct": round(100.0 * agg["w_score"] / agg["w_games"], 2)
        if agg["w_games"] else None,
        "black_games": agg["b_games"],
        "black_score_pct": round(100.0 * agg["b_score"] / agg["b_games"], 2)
        if agg["b_games"] else None,
        "nova_mean_move_ms": round(sum(agg["nova_ms"]) /
                                   max(len(agg["nova_ms"]), 1), 1),
        "nova_illegal_moves_total": sum(r["nova_illegal_moves"] for r in rows),
        "maia_illegal_moves_total": sum(r["maia_illegal_moves"] for r in rows),
        "nova_forfeits": sum(1 for r in rows if r["nova_forfeit"]),
        "maia_forfeits": sum(1 for r in rows if r["maia_forfeit"]),
        "crashes_restarted": 0,
        "per_opening_scores": {str(k): v for k, v in agg["per_opening"].items()},
        "movetime_ms": movetime_ms, "max_plies": max_plies, "seed": seed,
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--series", action="append", default=[],
                    help="only run these series (repeatable); default: all")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(REPO / args.config))
    matches = list(cfg["matches"])
    if args.series:
        wanted = set(args.series)
        matches = [s for s in matches if s["series"] in wanted]
        missing = wanted - {s["series"] for s in matches}
        if missing:
            raise SystemExit(f"unknown series: {sorted(missing)}")
    out_dir = REPO / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # execution metadata: recorded once per invocation, before any game
    import hashlib
    meta = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": args.config,
        "series_filter": args.series,
        "seed": cfg["seed"],
        "lc0_path": cfg["lc0"],
        "weights_sha256": {},
        "nova_checkpoint_sha256": {},
        "nova_binary_sha256": {},
        "nova_env": {s["series"]: s.get("nova_env", {}) for s in matches},
        "host": os.uname().nodename,
        "python": sys.version.split()[0],
    }
    for w in sorted((REPO / cfg["weights_dir"]).glob("maia-*.pb.gz")):
        h = hashlib.sha256()
        with open(w, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        meta["weights_sha256"][w.name] = h.hexdigest()
    for spec in matches:
        argv = spec["nova_command"]
        for a in argv:
            if a.endswith((".npz", ".pt", ".nz13")):
                p = REPO / a
                if p.exists():
                    h = hashlib.sha256()
                    with open(p, "rb") as f:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            h.update(chunk)
                    meta["nova_checkpoint_sha256"][a] = h.hexdigest()
        env_vals = spec.get("nova_env", {}) or {}
        for a in env_vals.values():
            if str(a).endswith((".npz", ".pt", ".nz13")) and a not in meta["nova_checkpoint_sha256"]:
                p = REPO / a if not os.path.isabs(a) else Path(a)
                if p.is_file():
                    meta["nova_checkpoint_sha256"][a] = hashlib_sha256(p)
        for a in argv[:1]:
            p = REPO / a if not os.path.isabs(a) else Path(a)
            if p.is_file():
                meta["nova_binary_sha256"][a] = hashlib_sha256(p)
    with open(out_dir / "MAIA_EXECUTION_METADATA.json", "a") as f:
        f.write(json.dumps(meta, indent=1) + "\n")
    results_path = out_dir / "MAIA_MATCH_RESULTS.csv"
    pgn_path = out_dir / "MAIA_MATCHES.pgn"
    new_file = not results_path.exists()
    if new_file:
        with open(results_path, "a", newline="") as f:
            csv.writer(f).writerow(RESULTS_HEADER)
    summaries = []
    for spec in matches:
        for level in spec.get("maia_levels", [1100, 1200, 1300, 1400, 1500]):
            s = run_level(
                series=spec["series"], version=spec["version"],
                checkpoint_sha=spec["checkpoint_sha256"], level=level,
                games=spec["games"], movetime_ms=spec["movetime_ms"],
                max_plies=spec["max_plies"],
                nova_argv=[str(REPO / a) if not os.path.isabs(a) else a
                           for a in spec["nova_command"]],
                nova_options=spec.get("nova_options", {}),
                nova_env=spec.get("nova_env", {}),
                maia_lc0=REPO / cfg["lc0"],
                weights_dir=REPO / cfg["weights_dir"],
                results_path=results_path, pgn_path=pgn_path,
                seed=cfg["seed"],
            )
            summaries.append(s)
            with open(out_dir / f"summary_{spec['series']}_maia{level}.json",
                      "w") as f:
                json.dump(s, f, indent=1)
    with open(out_dir / f"summaries_{int(time.time())}.json", "w") as f:
        json.dump(summaries, f, indent=1)
    print(json.dumps([{k: s[k] for k in
                       ("series", "maia_level", "games", "wins", "draws",
                        "losses", "score_pct", "elo_estimate",
                        "elo_ci95_low", "elo_ci95_high")}
                      for s in summaries], indent=1))


if __name__ == "__main__":
    main()
