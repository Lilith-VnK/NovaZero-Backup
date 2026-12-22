"""NovaZero Phase 15: resumable head-to-head match driver on top of match_v2.

Runs one paired-opening match, stores the result under --out (result.json, games.pgn,
records.jsonl) and writes summary.json with W-D-L, score, Elo and 95% CI (profile
likelihood score method from match_v2), forfeits, illegals, overruns and move times.
A completed result.json with the requested number of games is skipped.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def run_match(args) -> Path:
    out_dir = (ROOT / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "result.json"
    if res_path.exists():
        d = json.loads(res_path.read_text())
        if d.get("games") == args.games:
            print(f"[skip] {args.name}: already complete ({d['games']} games)", flush=True)
            return res_path
    cmd = [
        sys.executable, "-m", "experimental.phase13.tools.match_v2",
        "--candidate-cmd", args.cand_cmd,
        "--candidate-name", args.name + "_cand",
        "--opponent-cmd", args.opp_cmd,
        "--opponent-name", args.name + "_opp",
        "--tc", args.tc,
        "--games", str(args.games),
        "--workers", str(args.workers),
        "--max-plies", str(args.max_plies),
        "--seed", str(args.seed),
        "--openings", args.openings,
        "--out", str(res_path),
        "--pgn", str(out_dir / "games.pgn"),
        "--resume-jsonl", str(out_dir / "records.jsonl"),
    ]
    for opt in [f"EvalFile={args.cand_eval}", "Hash=64", "Threads=1"] + list(args.cand_option or []):
        cmd += ["--candidate-option", opt]
    for opt in [f"EvalFile={args.opp_eval}", "Hash=64", "Threads=1"] + list(args.opp_option or []):
        cmd += ["--opponent-option", opt]
    print(f"[run] {args.name}", flush=True)
    with open(out_dir / "runner.log", "a") as log:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"match {args.name} failed with exit code {proc.returncode}")
    return res_path


def summarize(args, path: Path) -> dict:
    from experimental.phase13.tools.match_v2 import profile_elo_ci, sha256_file
    d = json.loads(path.read_text())
    records = d["records"]
    elo = profile_elo_ci(d["wins"], d["draws"], d["losses"])
    non_forfeit = [r for r in records if r.get("score") is not None and not r.get("candidate_time_forfeit") and not r.get("opponent_time_forfeit")]
    # Normal-play score excluding games decided by a time forfeit (both sides).
    nf_w = sum(1 for r in non_forfeit if r["score"] == 1.0)
    nf_l = sum(1 for r in non_forfeit if r["score"] == 0.0)
    nf_d = len(non_forfeit) - nf_w - nf_l
    nf_elo = profile_elo_ci(nf_w, nf_d, nf_l) if non_forfeit else None
    term = Counter(str(r.get("termination", "")).split(":")[0] for r in records)
    cand_eval = Path(args.cand_eval)
    opp_eval = Path(args.opp_eval)
    s = {
        "name": args.name,
        "candidate": {
            "engine": args.cand_cmd,
            "engine_sha256": sha256_file(ROOT / args.cand_cmd) if (ROOT / args.cand_cmd).exists() else None,
            "weights": args.cand_eval,
            "weights_sha256": sha256_file(cand_eval) if cand_eval.exists() else None,
            "options": d.get("candidate_options"),
        },
        "opponent": {
            "engine": args.opp_cmd,
            "engine_sha256": sha256_file(ROOT / args.opp_cmd) if (ROOT / args.opp_cmd).exists() else None,
            "weights": args.opp_eval,
            "weights_sha256": sha256_file(opp_eval) if opp_eval.exists() else None,
            "options": d.get("opponent_options"),
        },
        "protocol": d.get("protocol"),
        "time_control": d["time_control"],
        "time_control_label": d["time_control_label"],
        "openings_bank": d["openings_bank"],
        "openings_count": d["openings_count"],
        "max_plies": d["max_plies"],
        "seed": d["seed"],
        "games": d["games"],
        "wins": d["wins"],
        "draws": d["draws"],
        "losses": d["losses"],
        "score_pct": round(100.0 * d["score"], 2),
        "elo": elo["elo"],
        "elo_ci95_low": elo["ci95_low"],
        "elo_ci95_high": elo["ci95_high"],
        "elo_method": "profile_likelihood_score",
        "elo_ci_excludes_zero": bool(elo["ci95_low"] > 0 or elo["ci95_high"] < 0),
        "candidate_forfeits": d.get("candidate_forfeits", 0),
        "opponent_forfeits": d.get("opponent_forfeits", 0),
        "candidate_illegal_moves": d.get("candidate_illegal_moves", 0),
        "opponent_illegal_moves": d.get("opponent_illegal_moves", 0),
        "overruns_candidate": d.get("overruns_candidate", 0),
        "overruns_opponent": d.get("overruns_opponent", 0),
        "terminations": dict(sorted(term.items())),
        "candidate_mean_move_s": d.get("candidate_mean_move_s"),
        "opponent_mean_move_s": d.get("opponent_mean_move_s"),
        "by_color": {k: {kk: vv for kk, vv in v.items() if kk != "per_opening"} for k, v in d.get("by_color", {}).items()},
        "non_forfeit": {
            "games": len(non_forfeit), "wins": nf_w, "draws": nf_d, "losses": nf_l,
            "score_pct": round(100.0 * (nf_w + 0.5 * nf_d) / len(non_forfeit), 2) if non_forfeit else None,
            "elo": nf_elo["elo"] if nf_elo else None,
            "elo_ci95_low": nf_elo["ci95_low"] if nf_elo else None,
            "elo_ci95_high": nf_elo["ci95_high"] if nf_elo else None,
        },
        "wall_seconds": d.get("wall_seconds"),
        "result_path": str(path.relative_to(ROOT)),
    }
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cand-cmd", default="experimental/phase15/engine/nz15")
    ap.add_argument("--cand-eval", required=True)
    ap.add_argument("--cand-option", action="append", default=[])
    ap.add_argument("--opp-cmd", default="experimental/phase15/engine/nz15")
    ap.add_argument("--opp-eval", required=True)
    ap.add_argument("--opp-option", action="append", default=[])
    ap.add_argument("--tc", default="nodes:6000")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--openings", default="phase13_100")
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args(argv)
    for attr in ("cand_eval", "opp_eval"):
        p = Path(getattr(args, attr)).resolve()
        setattr(args, attr, str(p))
    path = run_match(args)
    s = summarize(args, path)
    (path.parent / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s[k] for k in ("name", "games", "wins", "draws", "losses", "score_pct", "elo",
                                         "elo_ci95_low", "elo_ci95_high", "candidate_forfeits", "opponent_forfeits",
                                         "candidate_illegal_moves", "opponent_illegal_moves", "non_forfeit",
                                         "wall_seconds")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
