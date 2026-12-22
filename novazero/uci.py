"""UCI front-end for the NovaZero1_GMStyle hybrid engine.

Usage:
  python -m novazero.uci [--model PATH] [--second-model PATH] [--style PATH]
                         [--depth N] [--movetime-ms MS]

Only numpy + the native C++ library are needed at runtime (no torch, no python-chess).
Search is time-bounded by the main search plus verification budgets, so a move always
completes inside the allocated UCI clock/movetime budget.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from . import board as B
from .hybrid import HybridEngine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts/rl_smoke/promoted/model_export.npz"
DEFAULT_SECOND = ROOT / "artifacts/smoke/model_export.npz"
DEFAULT_STYLE = ROOT / "artifacts/phase3/style/style_net.npz"

ENGINE_NAME = "NovaZero1_GMStyle"
ENGINE_AUTHOR = "NovaZero1"


def _play_uci_moves(bd: B.Board, moves: list[str]) -> None:
    for token in moves:
        try:
            match = B.uci_to_move(token, bd)
        except (ValueError, IndexError):
            return
        if match not in bd.legal_moves():
            return
        bd.make_move(match)


class UCIEngine:
    def __init__(self, model: str, second_model: str | None, style: str | None,
                 depth: int = 64, movetime_ms: float = 0.0, name: str = ENGINE_NAME,
                 use_lmr: bool = True, check_extension: bool = False):
        self.name = name
        self.depth = int(depth)
        self.movetime_ms = float(movetime_ms)
        self.use_style = style is not None
        self.style_weight = 1.0
        self.objective_margin_cp = 40 if self.use_style else 0
        self.risk_aversion = 0.5
        self.refine_root_moves = 16 if self.use_style else 0
        self.move_overhead_ms = 5.0
        self.policy_ordering = False
        self.use_lmr = bool(use_lmr)
        self.check_extension = bool(check_extension)
        self.hash_mb = 16
        self.threads = 1
        self.model_path = str(model)
        self.second_model_path = second_model
        self.style_path = style
        self._engine: HybridEngine | None = None
        self.board = B.Board(B.START_FEN)

    def _style_active(self) -> bool:
        return bool(self.use_style and self.style_path)

    def _build_engine(self) -> HybridEngine:
        active = self._style_active()
        eng = HybridEngine(
            self.model_path,
            style_path=self.style_path if active else None,
            second_model_path=self.second_model_path,
            search_config={"max_depth": self.depth, "tt_bits": self._tt_bits(),
                           "policy_ordering": self.policy_ordering,
            "use_lmr": self.use_lmr, "check_extension": self.check_extension},
            objective_margin_cp=self.objective_margin_cp if active else 0,
            style_weight=self.style_weight,
            risk_aversion=self.risk_aversion,
            refine_root_moves=self.refine_root_moves if active else 0,
        )
        self._engine = eng
        return eng

    def _tt_bits(self) -> int:
        entries = max(1, int(self.hash_mb) * 1024 * 1024 // 16)
        return max(12, min(22, int(round(math.log2(entries)))))

    def _apply_search_settings(self, eng: HybridEngine) -> None:
        active = self._style_active()
        eng.set_style(self.style_path if active else None)
        eng.objective_margin_cp = int(self.objective_margin_cp) if active else 0
        eng.style_weight = float(self.style_weight)
        eng.risk_aversion = float(self.risk_aversion)
        eng.refine_root_moves = int(self.refine_root_moves) if active else 0
        eng.search_config = {
            "max_depth": int(self.depth),
            "tt_bits": self._tt_bits(),
            "policy_ordering": bool(self.policy_ordering),
            "use_lmr": bool(self.use_lmr),
            "check_extension": bool(self.check_extension),
        }

    def handle(self, line: str, out=None) -> tuple[bool, str | None]:
        out = out or (lambda s: print(s, flush=True))
        parts = line.strip().split()
        if not parts:
            return True, None
        cmd = parts[0].lower()
        if cmd == "uci":
            out(f"id name {self.name}")
            out(f"id author {ENGINE_AUTHOR}")
            out("option name UseStyle type check default true")
            out("option name StyleWeight type spin default 100 min 0 max 300")
            out("option name ObjectiveMarginCp type spin default 40 min 0 max 500")
            out("option name RiskAversion type spin default 50 min 0 max 200")
            out("option name RefineRootMoves type spin default 16 min 0 max 64")
            out("option name PolicyOrdering type check default false")
            out(f"option name UseLmr type check default {str(self.use_lmr).lower()}")
            out(f"option name CheckExtension type check default {str(self.check_extension).lower()}")
            out(f"option name Depth type spin default {self.depth} min 1 max 64")
            out("option name Move Overhead type spin default 15 min 0 max 1000")
            out(f"option name Hash type spin default 16 min 1 max 1024")
            out("option name Threads type spin default 1 min 1 max 1")
            out("uciok")
        elif cmd == "isready":
            if self._engine is None:
                self._build_engine()
            out("readyok")
        elif cmd == "ucinewgame":
            self.board = B.Board(B.START_FEN)
            if self._engine is not None:
                self._apply_search_settings(self._engine)
        elif cmd == "setoption":
            self._setoption(parts[1:])
        elif cmd == "position":
            self._position(parts[1:])
        elif cmd == "go":
            best = self._go(parts[1:], out)
            return True, best
        elif cmd in ("quit", "exit"):
            return False, None
        elif cmd in ("stop", "ponderhit", "debug", "register", "setoption"):
            pass
        return True, None

    def _setoption(self, parts: list[str]) -> None:
        if "name" not in parts:
            return
        i = parts.index("name")
        if "value" in parts:
            j = parts.index("value")
            name = " ".join(parts[i + 1:j]).lower()
            value = " ".join(parts[j + 1:])
        else:
            name = " ".join(parts[i + 1:]).lower()
            value = ""
        if name == "usestyle":
            self.use_style = value.lower() in ("true", "1", "yes", "on")
        elif name == "styleweight":
            self.style_weight = _to_float(value, 100.0) / 100.0
        elif name == "objectivemargincp":
            self.objective_margin_cp = int(_to_float(value, 40.0))
        elif name == "riskaversion":
            self.risk_aversion = _to_float(value, 50.0) / 100.0
        elif name == "refinerootmoves":
            self.refine_root_moves = int(_to_float(value, 16.0))
        elif name == "policyordering":
            self.policy_ordering = value.lower() in ("true", "1", "yes", "on")
        elif name == "uselmr":
            self.use_lmr = value.lower() in ("true", "1", "yes", "on")
        elif name == "checkextension":
            self.check_extension = value.lower() in ("true", "1", "yes", "on")
        elif name == "depth":
            self.depth = max(1, min(64, int(_to_float(value, 64.0))))
        elif name in ("move overhead", "moveoverhead"):
            self.move_overhead_ms = max(0.0, _to_float(value, 15.0))
        elif name == "hash":
            self.hash_mb = max(1, int(_to_float(value, 16.0)))
        elif name == "threads":
            self.threads = 1
        # Rebuild is lazy: weights stay loaded, settings are applied on next search.

    def _position(self, parts: list[str]) -> None:
        if not parts:
            return
        if parts[0] == "startpos":
            self.board = B.Board(B.START_FEN)
            rest = parts[1:]
        elif parts[0] == "fen":
            fen_parts = []
            i = 1
            while i < len(parts) and parts[i] != "moves":
                fen_parts.append(parts[i])
                i += 1
            self.board = B.Board(" ".join(fen_parts))
            rest = parts[i:]
        else:
            return
        if rest and rest[0] == "moves":
            _play_uci_moves(self.board, rest[1:])

    def _budget(self, args: list[str]) -> tuple[float | None, int | None, int | None, bool]:
        kv: dict[str, str] = {}
        i = 0
        while i < len(args):
            k = args[i]
            if i + 1 < len(args) and args[i + 1] not in (
                "wtime", "btime", "winc", "binc", "movetime", "depth", "nodes",
                "movestogo", "infinite", "ponder",
            ):
                kv[k] = args[i + 1]
                i += 2
            else:
                kv[k] = "1"
                i += 1
        infinite = "infinite" in kv or "ponder" in kv
        depth_override = int(kv["depth"]) if "depth" in kv else None
        node_override = int(kv["nodes"]) if "nodes" in kv else None
        overhead = self.move_overhead_ms / 1000.0
        if depth_override is not None and not any(
            k in kv for k in ("movetime", "wtime", "btime", "infinite", "ponder")
        ):
            return None, depth_override, node_override, infinite
        if "movetime" in kv:
            budget = float(kv["movetime"]) / 1000.0
        elif "wtime" in kv or "btime" in kv:
            white = self.board.turn == B.WHITE
            remaining_ms = float(kv.get("wtime" if white else "btime", 0.0))
            inc_ms = float(kv.get("winc" if white else "binc", 0.0))
            movestogo = int(kv["movestogo"]) if "movestogo" in kv else 0
            spend_ms = remaining_ms / max(movestogo, 20) + 0.8 * inc_ms
            if movestogo:
                spend_ms = remaining_ms / max(movestogo, 1) * 0.9 + 0.5 * inc_ms
            spend_ms = min(spend_ms, max(1.0, remaining_ms * 0.25))
            budget = max(0.001, spend_ms / 1000.0 - overhead * 0.5)
        elif infinite:
            budget = max(0.05, (self.movetime_ms or 1000.0) / 1000.0)
        elif self.movetime_ms > 0:
            budget = self.movetime_ms / 1000.0
        else:
            budget = 0.1
        budget = max(0.001, budget - overhead)
        return budget, depth_override, node_override, infinite

    def _go(self, args: list[str], out) -> str:
        legal = self.board.legal_moves()
        if not legal:
            out("bestmove 0000")
            return "0000"
        if len(legal) == 1:
            mv = B.move_uci(legal[0])
            out(f"info depth 0 score cp 0 nodes 0 pv {mv}")
            out(f"bestmove {mv}")
            return mv
        if self._engine is None:
            self._build_engine()
        eng = self._engine
        self._apply_search_settings(eng)
        budget, depth_override, node_override, _ = self._budget(args)
        max_depth = int(depth_override if depth_override is not None else self.depth)
        if budget is None:
            main_limit = 0.0
            verify_limit = 0.0
        else:
            main_limit = max(0.001, 0.45 * budget)
            verify_limit = max(0.001, 0.20 * budget)
        eng.search_config["time_limit"] = main_limit
        eng.search_config["max_depth"] = max(1, max_depth)
        eng.search_config["node_limit"] = int(node_override or 0)
        eng.verify_time_limit = verify_limit
        t0 = time.time()
        res = eng.analyze(self.board)
        elapsed = time.time() - t0
        search = res["search"]
        uci = res["uci"]
        depth = int(search["depth"])
        score = int(res["score"])
        nodes = int(search["nodes"])
        nps = int(nodes / max(search["elapsed"], 1e-6))
        out(f"info depth {depth} score cp {score} nodes {nodes} nps {nps} "
            f"time {int(max(elapsed, search['elapsed']) * 1000)} pv {uci}")
        out(f"info string {res['explanation']}")
        out(f"bestmove {uci}")
        return uci


def _to_float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--second-model", default=str(DEFAULT_SECOND))
    ap.add_argument("--style", default=str(DEFAULT_STYLE))
    ap.add_argument("--no-style", action="store_true")
    ap.add_argument("--depth", type=int, default=64)
    ap.add_argument("--movetime-ms", type=float, default=0.0)
    ap.add_argument("--name", default=ENGINE_NAME)
    ap.add_argument("--opt", action="append", default=[], metavar="NAME=VALUE",
                    help="set a UCI option before the first position (repeatable)")
    args = ap.parse_args(argv)
    style = None if args.no_style or not args.style or not Path(args.style).exists() else args.style
    second = args.second_model if args.second_model and Path(args.second_model).exists() else None
    engine = UCIEngine(args.model, second, style, depth=args.depth,
                       movetime_ms=args.movetime_ms, name=args.name)
    # Load weights and allocate the transposition table before the first "go" so the
    # first move of a game is not charged with one-time startup cost.
    engine._build_engine()
    for spec in args.opt:
        if "=" in spec:
            k, v = spec.split("=", 1)
            engine._setoption(["name", k, "value", v])
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        keep, best = engine.handle(line)
        if not keep:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
