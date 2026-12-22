"""Verify all new gauntlet stage records and PGNs (6000 and 12000 nodes)."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.pgn

REPO = Path(__file__).resolve().parents[4]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT = ROOT / "verification" / "gauntlet_verification.json"
EVAL_C = "artifacts/phase13/models/exp_hyb_h128/nnue_hkp.nz13"
EVAL_O = "artifacts/phase13/models/exp_kb1_h256_e12/nnue_hkp.nz13"


def verify_stage(tc: int, st: int) -> dict:
    raw = ROOT / f"raw/{tc}/stage{st}_200.json"
    pgn = ROOT / f"raw/{tc}/stage{st}_200.pgn"
    tdir = ROOT / f"logs/transcripts_{tc}_stage{st}"
    d = json.loads(raw.read_text())
    recs = d["records"]
    games = []
    with pgn.open() as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            games.append(g)
    issues: list[str] = []
    if len(games) != len(recs):
        issues.append(f"pgn count {len(games)} != records {len(recs)}")
    legal = 0
    go_seen = {"cand": set(), "opp": set()}
    n_logs = 0
    for i, (r, g) in enumerate(zip(recs, games)):
        b = chess.Board(r.get("initial_fen") or chess.STARTING_FEN)
        mvs = list(g.mainline_moves())
        try:
            for mv in mvs:
                if mv not in b.legal_moves:
                    raise ValueError(f"illegal {mv}")
                b.push(mv)
            if not b.is_valid():
                raise ValueError("invalid final position")
            legal += 1
        except Exception as exc:
            issues.append(f"game {i} replay failed: {exc}")
        if g.headers.get("Result") != r["result"]:
            issues.append(f"game {i} pgn result mismatch")
        if len(mvs) != r["plies"] or [m.uci() for m in mvs] != r["opening"].split() + r["moves"]:
            issues.append(f"game {i} move list mismatch")
        if r["termination"] == "checkmate" and not b.is_checkmate():
            issues.append(f"game {i} not checkmate")
        if r["engine_meta"]["cand"]["options"]["EvalFile"]["default"] != EVAL_C:
            issues.append(f"game {i} candidate evalfile wrong")
        if r["engine_meta"]["opp"]["options"]["EvalFile"]["default"] != EVAL_O:
            issues.append(f"game {i} opponent evalfile wrong")
        for side, want_moves in (("cand", r["candidate_white"]), ("opp", not r["candidate_white"])):
            p = tdir / f"game_{r['game']:04d}_{side}.uci.log"
            if not p.exists():
                issues.append(f"missing transcript {p.name}")
                continue
            n_logs += 1
            txt = p.read_text()
            m = re.search(r"option name EvalFile type string default (\S+)", txt)
            want = EVAL_C if side == "cand" else EVAL_O
            if not m or m.group(1) != want:
                issues.append(f"transcript evalfile mismatch game {r['game']} {side}")
            for gcmd in re.findall(r"^>> go (.+)$", txt, re.M):
                go_seen[side].add(gcmd.strip())
            bms = re.findall(r"^<< bestmove (\S+)", txt, re.M)
            b2 = chess.Board(r.get("initial_fen") or chess.STARTING_FEN)
            for u in r["opening"].split():
                b2.push_uci(u)
            side_moves = []
            for u in r["moves"]:
                if (b2.turn == chess.WHITE) == want_moves:
                    side_moves.append(u)
                b2.push_uci(u)
            if bms != side_moves:
                issues.append(f"transcript bestmove mismatch game {r['game']} {side}")
    for side in ("cand", "opp"):
        if go_seen[side] != {f"nodes {tc}"}:
            issues.append(f"{side} go commands unexpected: {sorted(go_seen[side])}")
    by_op = defaultdict(list)
    for r in recs:
        by_op[r["opening_index"]].append(r)
    paired = all(sorted(x["candidate_white"] for x in v) == [False, True] for v in by_op.values())
    if not paired:
        issues.append("opening pairs not color-balanced")
    bins = sorted({r["engine_meta"]["cand"]["binary_sha256"] for r in recs} |
                  {r["engine_meta"]["opp"]["binary_sha256"] for r in recs})
    return {
        "condition": f"nodes{tc}", "stage": st, "games": len(recs),
        "games_expected_including_baseline_replay": 200,
        "legal_replay_games": legal,
        "transcript_logs_checked": n_logs,
        "paired_openings": len(by_op),
        "color_balanced": paired,
        "candidate_wins": sum(1 for r in recs if r["score"] == 1.0),
        "draws": sum(1 for r in recs if r["score"] == 0.5),
        "candidate_losses": sum(1 for r in recs if r["score"] == 0.0),
        "binary_sha256": bins,
        "forfeits": [d.get("candidate_forfeits"), d.get("opponent_forfeits")],
        "illegal_moves": [d.get("candidate_illegal_moves"), d.get("opponent_illegal_moves")],
        "overruns": d.get("overruns"),
        "max_plies": d.get("max_plies"),
        "issues": issues,
        "valid": len(issues) == 0,
    }


def main() -> int:
    res = {"protocol": "h128_vs_h256_large_gauntlet_verification_v1", "stages": []}
    for tc in (6000, 12000):
        for st in range(1, 6):
            res["stages"].append(verify_stage(tc, st))
    res["all_valid"] = all(s["valid"] for s in res["stages"])
    res["total_records_checked"] = sum(s["games"] for s in res["stages"])
    res["total_legal_replays"] = sum(s["legal_replay_games"] for s in res["stages"])
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    for s in res["stages"]:
        print(f"{s['condition']} stage{s['stage']}: games={s['games']} legal={s['legal_replay_games']} "
              f"valid={s['valid']} issues={s['issues'][:2]} W/D/L={s['candidate_wins']}/{s['draws']}/{s['candidate_losses']}")
    print("all_valid", res["all_valid"], "records", res["total_records_checked"], "legal", res["total_legal_replays"])
    return 0 if res["all_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
