"""Phase 5 search-component ablation at a fixed node budget (self-play).

Each variant is played against the baseline configuration with identical weights and
opening/colour pairs, so only the toggled search component differs.

Usage: python -m novazero.phase5_search --config configs/phase5_search_ablation.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from . import board as B
from . import native as N
from .gauntlet import elo_estimate, sprt_bounds, sprt_decision, sprt_llr


def _apply_opening(bd: B.Board, moves: list[str]) -> None:
    for token in moves:
        if not bd.make_uci(token):
            raise ValueError(f"illegal opening move {token}")


def play_game(opening: list[str], cfg_white: dict, cfg_black: dict,
              max_plies: int, adjudicate_cp: int) -> dict:
    bd = B.Board(B.START_FEN)
    _apply_opening(bd, opening)
    seen: dict[int, int] = {}
    nodes = 0
    depth_sum = 0
    plies = 0
    for ply in range(max_plies):
        if bd.is_game_over():
            if bd.in_check():
                winner = "black" if bd.turn == B.WHITE else "white"
            else:
                winner = "draw"
            return {"result": winner, "plies": ply, "nodes": nodes, "mean_depth": depth_sum / max(plies, 1)}
        key = bd.zobrist()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 3:
            return {"result": "draw", "plies": ply, "nodes": nodes, "mean_depth": depth_sum / max(plies, 1)}
        cfg = cfg_white if bd.turn == B.WHITE else cfg_black
        res = N.search_ex(bd.fen(), cfg)
        mv = int(res["best_move"])
        if mv not in bd.legal_moves():
            raise RuntimeError(f"illegal engine move at {bd.fen()}: {mv}")
        nodes += int(res["nodes"])
        depth_sum += int(res["depth"])
        plies += 1
        bd.make_move(mv)
    _, cp = N.eval_fen(bd.fen())
    white_to_move = bd.turn == B.WHITE
    if cp >= adjudicate_cp:
        winner = "white" if white_to_move else "black"
    elif cp <= -adjudicate_cp:
        winner = "black" if white_to_move else "white"
    else:
        winner = "draw"
    return {"result": winner, "plies": max_plies, "nodes": nodes, "mean_depth": depth_sum / max(max_plies, 1)}


def match_variant(openings: list[list[str]], base: dict, variant: dict,
                  nodes: int, max_depth: int, max_plies: int, adjudicate_cp: int,
                  games_per_opening: int) -> dict:
    base_cfg = {**base, "node_limit": nodes, "max_depth": max_depth, "time_limit": 0.0,
                "tt_bits": int(base.get("tt_bits", 14))}
    var_cfg = {**variant, "node_limit": nodes, "max_depth": max_depth, "time_limit": 0.0,
               "tt_bits": int(variant.get("tt_bits", 14))}
    wins = draws = losses = 0
    total_nodes = 0
    total_plies = 0
    depth_sum = 0.0
    games = []
    for opening in openings:
        for cycle in range(games_per_opening // 2):
            for variant_is_white in ((True, False) if cycle % 2 == 0 else (False, True)):
                if variant_is_white:
                    rec = play_game(opening, var_cfg, base_cfg, max_plies, adjudicate_cp)
                    variant_colour = "white"
                else:
                    rec = play_game(opening, base_cfg, var_cfg, max_plies, adjudicate_cp)
                    variant_colour = "black"
                if rec["result"] == "draw":
                    outcome = "draw"
                elif rec["result"] == variant_colour:
                    outcome = "win"
                else:
                    outcome = "loss"
                wins += outcome == "win"
                draws += outcome == "draw"
                losses += outcome == "loss"
                total_nodes += rec["nodes"]
                total_plies += rec["plies"]
                depth_sum += rec["mean_depth"] * rec["plies"]
                games.append({"opening": " ".join(opening), "variant_colour": variant_colour,
                              "outcome": outcome, "plies": rec["plies"], "nodes": rec["nodes"]})
    n = wins + draws + losses
    elo, ci = elo_estimate(wins, draws, losses)
    return {
        "games": n, "wins": wins, "draws": draws, "losses": losses,
        "score": (wins + 0.5 * draws) / n if n else 0.0,
        "elo": elo, "elo_ci95": ci,
        "mean_plies": total_plies / n if n else 0.0,
        "mean_nodes_per_game": total_nodes / n if n else 0.0,
        "mean_game_depth": depth_sum / total_plies if total_plies else 0.0,
        "records": games,
    }


def run(config: dict) -> dict:
    N.load_model(config["model"])
    if config.get("second_model"):
        N.load_model_second(config["second_model"])
    openings = [o.split() if isinstance(o, str) else list(o) for o in config["openings"]]
    sprt = dict(config.get("sprt", {"elo0": -10.0, "elo1": 10.0, "alpha": 0.05, "beta": 0.05}))
    lower, upper = sprt_bounds(float(sprt["alpha"]), float(sprt["beta"]))
    max_plies = int(config.get("max_plies", 120))
    adjudicate_cp = int(config.get("adjudicate_cp", 200))
    games_per_opening = int(config.get("games_per_opening", 4))
    report = {
        "model": config["model"],
        "second_model": config.get("second_model"),
        "openings": len(openings),
        "games_per_opening": games_per_opening,
        "sprt": {**sprt, "lower": lower, "upper": upper},
        "experiments": [],
    }
    t0 = time.time()
    for exp in config["experiments"]:
        exp_rec = {"name": exp["name"], "nodes": int(exp["nodes"]), "max_depth": int(exp.get("max_depth", 64)),
                   "base": exp.get("base", {}), "variants": {}}
        for vname, overrides in exp["variants"].items():
            rec = match_variant(
                openings, exp.get("base", {}), overrides,
                int(exp["nodes"]), int(exp.get("max_depth", 64)), max_plies,
                adjudicate_cp, games_per_opening,
            )
            llr = sprt_llr(rec["wins"], rec["draws"], rec["losses"],
                           float(sprt["elo0"]), float(sprt["elo1"]))
            rec["overrides"] = overrides
            rec["sprt_llr"] = llr
            rec["sprt_decision"] = sprt_decision(llr, lower, upper)
            exp_rec["variants"][vname] = rec
            print(f"[{exp['name']}] {vname}: +{rec['wins']}={rec['draws']}-{rec['losses']} "
                  f"score={rec['score']:.3f} elo={rec['elo']:+.1f}+-{rec['elo_ci95']:.1f} "
                  f"llr={llr:+.2f} {rec['sprt_decision']}", flush=True)
        report["experiments"].append(exp_rec)
    report["elapsed_sec"] = time.time() - t0
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    report = run(cfg)
    out = Path(cfg.get("output", "artifacts/phase5/search_ablation.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
