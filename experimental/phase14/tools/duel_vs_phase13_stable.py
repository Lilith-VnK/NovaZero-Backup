#!/usr/bin/env python3
"""Head-to-head duel: strongest Phase 14 model vs Phase 13 stable release.

Runs three resumable 100-game matches (50 openings, both colors, wall-clock
time controls 10+0, 3+0 and 1+0) through the phase13 match runner and writes a
combined summary and Markdown report.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experimental.phase13.tools.match_v2 import profile_elo_ci, sha256_file  # noqa: E402

OUT_DIR = ROOT / "artifacts/phase14/h2h_phase13_stable_duel"
CANDIDATE_CMD = "experimental/phase14/engine/nz14"
CANDIDATE_NAME = "phase14_exp_hyb_h128_sf12"
CANDIDATE_EVAL = ROOT / "artifacts/phase14/models/exp_hyb_h128_sf12/nnue.nz14"
OPPONENT_CMD = "release/NovaZero3_GMStyle/engine/nz13"
OPPONENT_NAME = "phase13_stable_NovaZero3_GMStyle"
OPPONENT_EVAL = ROOT / "release/NovaZero3_GMStyle/weights/nnue_hkp_h128.nz13"
SERIES = [("10_0", "clock:600+0"), ("3_0", "clock:180+0"), ("1_0", "clock:60+0")]
GAMES = 100
WORKERS = 8
MAX_PLIES = 400
SEED = 20261221
OPENINGS = "phase13_100"
COMMON_OPTIONS = ["Hash=64", "Threads=1"]


def run_series(name: str, tc: str) -> Path:
    subdir = OUT_DIR / f"tc_{name}"
    out = subdir / "result.json"
    if out.exists():
        data = json.loads(out.read_text())
        if data.get("games") == GAMES:
            print(f"[skip] {name}: already complete ({data['games']} games)", flush=True)
            return out
    subdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "experimental.phase13.tools.match_v2",
        "--candidate-cmd", CANDIDATE_CMD,
        "--candidate-name", CANDIDATE_NAME,
        "--opponent-cmd", OPPONENT_CMD,
        "--opponent-name", OPPONENT_NAME,
        "--tc", tc,
        "--games", str(GAMES),
        "--workers", str(WORKERS),
        "--max-plies", str(MAX_PLIES),
        "--seed", str(SEED),
        "--openings", OPENINGS,
        "--out", str(out),
        "--pgn", str(subdir / "games.pgn"),
        "--resume-jsonl", str(subdir / "records.jsonl"),
    ]
    for opt in [f"EvalFile={CANDIDATE_EVAL}"] + COMMON_OPTIONS:
        cmd += ["--candidate-option", opt]
    for opt in [f"EvalFile={OPPONENT_EVAL}"] + COMMON_OPTIONS:
        cmd += ["--opponent-option", opt]
    print(f"[run] {name}: {' '.join(cmd)}", flush=True)
    with open(subdir / "runner.log", "a") as log:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"series {name} failed with exit code {proc.returncode}")
    return out


def series_stats(name: str, tc: str, path: Path) -> dict:
    d = json.loads(path.read_text())
    records = d["records"]
    term = Counter(r["termination"].split(":")[0] for r in records)
    cand_tf = sum(1 for r in records if r["candidate_time_forfeit"])
    opp_tf = sum(1 for r in records if r["opponent_time_forfeit"])
    elo = profile_elo_ci(d["wins"], d["draws"], d["losses"])
    return {
        "series": name,
        "time_control": tc,
        "time_control_label": d["time_control_label"],
        "games": d["games"],
        "candidate_wins": d["wins"],
        "draws": d["draws"],
        "candidate_losses": d["losses"],
        "score": d["score"],
        "score_ci95_low": elo["ci95_low_score"],
        "score_ci95_high": elo["ci95_high_score"],
        "elo": elo["elo"],
        "elo_ci95_low": elo["ci95_low"],
        "elo_ci95_high": elo["ci95_high"],
        "candidate_score_white": d["by_color"]["white"]["score"],
        "candidate_score_black": d["by_color"]["black"]["score"],
        "terminations": dict(sorted(term.items())),
        "candidate_time_forfeits": cand_tf,
        "opponent_time_forfeits": opp_tf,
        "candidate_illegal_moves": d["candidate_illegal_moves"],
        "opponent_illegal_moves": d["opponent_illegal_moves"],
        "candidate_mean_move_s": d["candidate_mean_move_s"],
        "opponent_mean_move_s": d["opponent_mean_move_s"],
        "max_plies": d["max_plies"],
        "openings_bank": d["openings_bank"],
        "seed": d["seed"],
        "candidate_binary_sha256": d["candidate_binary_sha256"],
        "opponent_binary_sha256": d["opponent_binary_sha256"],
        "result_path": str(path.relative_to(ROOT)),
        "pgn_path": str((path.parent / "games.pgn").relative_to(ROOT)),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [(name, tc, run_series(name, tc)) for name, tc in SERIES]
    per_series = [series_stats(name, tc, path) for name, tc, path in paths]
    all_records = []
    for _, _, path in paths:
        all_records.extend(json.loads(path.read_text())["records"])
    wins = sum(1 for r in all_records if r["score"] == 1.0)
    losses = sum(1 for r in all_records if r["score"] == 0.0)
    draws = len(all_records) - wins - losses
    overall_elo = profile_elo_ci(wins, draws, losses)
    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate": {
            "name": CANDIDATE_NAME,
            "description": "strongest Phase 14 model in all_vs_all_quick100 (rank 1) and vs Maia-2 Rapid 2000",
            "engine": CANDIDATE_CMD,
            "weights": str(CANDIDATE_EVAL.relative_to(ROOT)),
            "weights_sha256": sha256_file(CANDIDATE_EVAL),
        },
        "opponent": {
            "name": OPPONENT_NAME,
            "description": "official Phase 13 stable release (release/NovaZero3_GMStyle, v3.0.0)",
            "engine": OPPONENT_CMD,
            "weights": str(OPPONENT_EVAL.relative_to(ROOT)),
            "weights_sha256": sha256_file(OPPONENT_EVAL),
        },
        "protocol": "phase13_corrected_v1 (clock time control via UCI wtime/btime)",
        "players_per_games": "50 openings x 2 colors per time control, paired colors, identical opening order across time controls",
        "series": per_series,
        "overall": {
            "games": len(all_records),
            "candidate_wins": wins,
            "draws": draws,
            "candidate_losses": losses,
            "score": round((wins + 0.5 * draws) / max(len(all_records), 1), 4),
            "elo": overall_elo["elo"],
            "elo_ci95_low": overall_elo["ci95_low"],
            "elo_ci95_high": overall_elo["ci95_high"],
            "note": "pooled across three different time controls; per-series rows are the primary comparison",
        },
    }
    (OUT_DIR / "SUMMARY.json").write_text(json.dumps(summary, indent=1))
    lines = [
        "# NovaZero — Phase 14 terkuat vs Phase 13 stable (head-to-head)",
        "",
        f"- Generated: {summary['generated_utc']}",
        f"- Phase 14 (candidate): `{CANDIDATE_NAME}` — engine `{CANDIDATE_CMD}`",
        f"- Weights: `{summary['candidate']['weights']}` sha256 `{summary['candidate']['weights_sha256']}`",
        f"- Phase 13 stable (opponent): `{OPPONENT_NAME}` — engine `{OPPONENT_CMD}`",
        f"- Weights: `{summary['opponent']['weights']}` sha256 `{summary['opponent']['weights_sha256']}`",
        f"- Protocol: `{summary['protocol']}`; {GAMES} games per time control (50 openings x 2 colors), `--max-plies {MAX_PLIES}`, seed {SEED}",
        "",
        "## Per time control (Phase 14 perspective)",
        "",
        "| TC | Games | W-D-L | Score | Score 95% CI | Elo | Elo 95% CI | White score | Black score | P14 time forfeits | P13 time forfeits |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in per_series:
        lo = "n/a" if s["score_ci95_low"] is None else f"{s['score_ci95_low']:.3f}"
        hi = "n/a" if s["score_ci95_high"] is None else f"{s['score_ci95_high']:.3f}"
        elo_lo = "-inf" if s["elo_ci95_low"] is None else f"{s['elo_ci95_low']:.1f}"
        elo_hi = "+inf" if s["elo_ci95_high"] is None else f"{s['elo_ci95_high']:.1f}"
        lines.append(
            f"| {s['time_control_label']} | {s['games']} | {s['candidate_wins']}-{s['draws']}-{s['candidate_losses']} | "
            f"{s['score']:.4f} | {lo}..{hi} | {s['elo']:.1f} | {elo_lo}..{elo_hi} | "
            f"{s['candidate_score_white']:.3f} | {s['candidate_score_black']:.3f} | "
            f"{s['candidate_time_forfeits']} | {s['opponent_time_forfeits']} |"
        )
    lines += ["", "## Per time control details", ""]
    for s in per_series:
        lines += [
            f"### {s['time_control_label']} (`tc_{s['series']}`)",
            f"- Terminations: {json.dumps(s['terminations'])}",
            f"- Illegal moves: Phase 14 {s['candidate_illegal_moves']}, Phase 13 {s['opponent_illegal_moves']}",
            f"- Mean move time: Phase 14 {s['candidate_mean_move_s']:.4f} s, Phase 13 {s['opponent_mean_move_s']:.4f} s",
            f"- Result: `{s['result_path']}`, PGN: `{s['pgn_path']}`",
            "",
        ]
    ov = summary["overall"]
    lines += [
        "## Pooled (300 games, all time controls; descriptive only)",
        f"- W-D-L {ov['candidate_wins']}-{ov['draws']}-{ov['candidate_losses']}, score {ov['score']:.4f}, Elo {ov['elo']} (95% CI {ov['elo_ci95_low']}..{ov['elo_ci95_high']})",
        "",
    ]
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines))
    print(f"[done] summary written to {OUT_DIR / 'SUMMARY.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
