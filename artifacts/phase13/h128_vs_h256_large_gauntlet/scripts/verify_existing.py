"""Verify the existing 96-game H128 vs H256 match records (nodes6000 and nodes12000).

Checks raw records and PGNs for legality, result consistency, balanced colors,
paired openings, identical search limits, model provenance and statistic
reproduction. Writes verification/existing_96_verification.json.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.pgn

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

OUT = Path(__file__).resolve().parents[1] / "verification" / "existing_96_verification.json"


def elo_from_score(p: float) -> float | None:
    if p <= 0:
        return None
    if p >= 1:
        return None
    return -400.0 * math.log10(1.0 / p - 1.0)


def verify_one(name: str, json_path: Path, pgn_path: Path, transcript_dir: Path | None) -> dict:
    d = json.loads(json_path.read_text())
    recs = d["records"]
    issues: list[str] = []
    with pgn_path.open() as fh:
        games = []
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            games.append(g)
    if len(games) != len(recs):
        issues.append(f"pgn count {len(games)} != records {len(recs)}")
    legal = 0
    term_issues = 0
    for i, (r, g) in enumerate(zip(recs, games)):
        b = chess.Board(r["initial_fen"]) if r.get("initial_fen") else chess.Board()
        mvs = list(g.mainline_moves())
        ok = True
        try:
            for mv in mvs:
                if mv not in b.legal_moves:
                    raise ValueError(f"illegal {mv} in game {i}")
                b.push(mv)
            if not b.is_valid():
                raise ValueError("invalid final position")
        except Exception as exc:
            ok = False
            issues.append(f"game {i} replay failed: {exc}")
        if ok:
            legal += 1
        if g.headers.get("Result") != r["result"]:
            issues.append(f"game {i} pgn result {g.headers.get('Result')} != record {r['result']}")
        if len(mvs) != r["plies"]:
            issues.append(f"game {i} pgn plies {len(mvs)} != record {r['plies']}")
        if [m.uci() for m in mvs] != r["opening"].split() + r["moves"]:
            issues.append(f"game {i} moves differ from record")
        if r["termination"] == "checkmate" and not b.is_checkmate():
            term_issues += 1
            issues.append(f"game {i} termination checkmate but board not mate")
        if r["termination"] == "stalemate" and not b.is_stalemate():
            term_issues += 1
            issues.append(f"game {i} termination stalemate but board not stalemate")
    # colors / openings
    by_op = defaultdict(list)
    for r in recs:
        by_op[r["opening_index"]].append(r)
    paired = all(sorted(x["candidate_white"] for x in v) == [False, True] for v in by_op.values())
    same_line = all(len({x["opening"] for x in v}) == 1 for v in by_op.values())
    if not paired:
        issues.append("opening pairs are not color-balanced")
    if not same_line:
        issues.append("paired games do not share the opening line")
    # engine provenance and limits
    cand_eval = {r["engine_meta"]["cand"]["options"]["EvalFile"]["default"] for r in recs}
    opp_eval = {r["engine_meta"]["opp"]["options"]["EvalFile"]["default"] for r in recs}
    cand_bin = {r["engine_meta"]["cand"]["binary_sha256"] for r in recs}
    opp_bin = {r["engine_meta"]["opp"]["binary_sha256"] for r in recs}
    if len(cand_eval) != 1 or len(opp_eval) != 1 or cand_eval == opp_eval:
        issues.append(f"model substitution / eval files cand={cand_eval} opp={opp_eval}")
    transcript_summary = None
    if transcript_dir and transcript_dir.exists():
        go_seen = {"cand": set(), "opp": set()}
        n_logs = 0
        for r in recs:
            for side in ("cand", "opp"):
                p = transcript_dir / f"game_{r['game']:04d}_{side}.uci.log"
                if not p.exists():
                    issues.append(f"missing transcript {p}")
                    continue
                n_logs += 1
                txt = p.read_text()
                m = re.search(r"option name EvalFile type string default (\S+)", txt)
                want = cand_eval.pop() if False else None  # no-op
                want = (r["engine_meta"]["cand"] if side == "cand" else r["engine_meta"]["opp"])["options"]["EvalFile"]["default"]
                if not m or m.group(1) != want:
                    issues.append(f"transcript EvalFile mismatch game {r['game']} {side}")
                for gcmd in re.findall(r"^>> go (.+)$", txt, re.M):
                    go_seen[side].add(gcmd.strip())
                bms = re.findall(r"^<< bestmove (\S+)", txt, re.M)
                b = chess.Board(r["initial_fen"])
                for u in r["opening"].split():
                    b.push_uci(u)
                side_moves = []
                for u in r["moves"]:
                    if (side == "cand" and ((b.turn == chess.WHITE) == r["candidate_white"])) or (
                            side == "opp" and ((b.turn == chess.WHITE) != r["candidate_white"])):
                        side_moves.append(u)
                    b.push_uci(u)
                if bms != side_moves:
                    issues.append(f"transcript bestmove mismatch game {r['game']} {side}")
        transcript_summary = {"logs": n_logs, "go": {k: sorted(v) for k, v in go_seen.items()}}
        if len(go_seen["cand"]) != 1 or go_seen["cand"] != go_seen["opp"]:
            issues.append(f"search limits differ or unexpected: {go_seen}")
    w = sum(1 for r in recs if r["score"] == 1.0)
    dr = sum(1 for r in recs if r["score"] == 0.5)
    lo = sum(1 for r in recs if r["score"] == 0.0)
    n = len(recs)
    score = (w + 0.5 * dr) / n
    std_elo = elo_from_score(score)
    reported_p = (w + dr) / (w + lo + 2 * dr)
    reported_elo = elo_from_score(reported_p)
    stats = {
        "games": n, "wins": w, "draws": dr, "losses": lo,
        "score_pct": round(100 * score, 2),
        "standard_elo_from_score": round(std_elo, 1) if std_elo is not None else None,
        "reported_elo": d.get("elo"),
        "reported_elo_ci95": [d.get("elo_ci95_low"), d.get("elo_ci95_high")],
        "reported_elo_method": d.get("elo_ci_method"),
        "reported_elo_reproduced": round(reported_elo, 1) if reported_elo is not None else None,
        "reported_elo_formula": "(W+D)/(W+L+2D) -> Elo (draws counted twice in denominator; differs from score-based Elo)",
        "summary_matches_records": (d.get("wins"), d.get("draws"), d.get("losses")) == (w, dr, lo)
        and abs(d.get("score", -1) - round(score, 4)) < 1e-9,
    }
    if stats["reported_elo"] is not None and reported_elo is not None and abs(stats["reported_elo"] - round(reported_elo, 1)) > 0.05:
        issues.append("reported elo does not reproduce from raw records")
    return {
        "match": name,
        "source_json": str(json_path.relative_to(REPO)),
        "source_pgn": str(pgn_path.relative_to(REPO)),
        "games": n,
        "legal_replay_games": legal,
        "terminal_state_issues": term_issues,
        "color_balanced_pairs": paired,
        "paired_openings": len(by_op),
        "opening_lines_unique": len({tuple(r["opening"].split()) for r in recs}),
        "candidate_white_games": sum(1 for r in recs if r["candidate_white"]),
        "candidate_black_games": sum(1 for r in recs if not r["candidate_white"]),
        "candidate_evalfile": sorted(cand_eval),
        "opponent_evalfile": sorted(opp_eval),
        "candidate_binary_sha256": sorted(cand_bin),
        "opponent_binary_sha256": sorted(opp_bin),
        "time_control": d.get("time_control"),
        "opponent_time_control": d.get("opponent_time_control"),
        "max_plies": d.get("max_plies"),
        "forfeits": {"candidate": d.get("candidate_forfeits"), "opponent": d.get("opponent_forfeits")},
        "illegal_moves": {"candidate": d.get("candidate_illegal_moves"), "opponent": d.get("opponent_illegal_moves")},
        "overruns": d.get("overruns"),
        "transcripts": transcript_summary,
        "statistics": stats,
        "issues": issues,
        "valid": len(issues) == 0 and legal == n,
    }


def main() -> int:
    bdir = REPO / "artifacts/phase13/completion/benchmarks"
    tdir = REPO / "artifacts/phase13/completion/transcripts"
    result = {"protocol": "h128_vs_h256_existing_verification_v1", "matches": []}
    result["matches"].append(verify_one(
        "exp_hyb_h128_vs_exp_kb1_h256_e12_nodes6000",
        bdir / "hyb_h128_vs_kb1_h256_e12_nodes6000.json",
        bdir / "hyb_h128_vs_kb1_h256_e12_nodes6000.pgn",
        tdir / "hyb_vs_dense_nodes6000",
    ))
    result["matches"].append(verify_one(
        "exp_hyb_h128_vs_exp_kb1_h256_e12_nodes12000",
        bdir / "hyb_h128_vs_kb1_h256_e12_nodes12000.json",
        bdir / "hyb_h128_vs_kb1_h256_e12_nodes12000.pgn",
        tdir / "hyb_vs_dense_nodes12000",
    ))
    result["all_valid"] = all(m["valid"] for m in result["matches"])
    result["message_label_discrepancy"] = (
        "Request text listed draws=21 and H256 wins=13; raw 96-game records/PGNs show "
        "H128 wins=62, draws=13, H256 wins=21 (score 68.5/96 = 71.35%)."
    )
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0 if result["all_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
