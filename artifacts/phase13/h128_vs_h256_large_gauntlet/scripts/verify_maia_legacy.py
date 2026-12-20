"""Verify and report the isolated legacy Maia series (phase1/5/7) run."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.pgn

REPO = Path(__file__).resolve().parents[4]
ROOT = Path(__file__).resolve().parents[1]
LEG = ROOT / "maia_legacy"
RES = LEG / "results"
sys.path.insert(0, str(REPO))
from benchmarks.maia.openings import OPENING_BANK

SERIES = ["phase1_classical", "phase5_official", "phase7_candidate"]
LEVELS = [1100, 1200, 1300, 1400, 1500]


def maia_elo(score: float, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = score / n
    p = min(max(p, 1.0 / (2 * n)), 1.0 - 1.0 / (2 * n))
    elo = -400.0 * math.log10(1.0 / p - 1.0)
    sigma = math.sqrt(p * (1.0 - p) / n)
    dsigma = 400.0 / math.log(10) * sigma / (p * (1.0 - p))
    return elo, 1.96 * dsigma


def main() -> int:
    issues: list[str] = []
    rows = list(csv.DictReader(open(RES / "MAIA_MATCH_RESULTS.csv")))
    pgn_path = RES / "MAIA_MATCHES.pgn"
    games = []
    with pgn_path.open() as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            games.append(g)
    if len(games) != len(rows):
        issues.append(f"pgn count {len(games)} != csv rows {len(rows)}")
    by_sl = defaultdict(list)
    for r in rows:
        by_sl[(r["series"], int(r["maia_level"]))].append(r)
    expected_keys = {(s, lv) for s in SERIES for lv in LEVELS}
    extra = set(by_sl) - expected_keys
    missing = expected_keys - set(by_sl)
    if extra:
        issues.append(f"unexpected series/level: {sorted(extra)}")
    if missing:
        issues.append(f"missing series/level: {sorted(missing)}")
    legal = 0
    for i, (r, g) in enumerate(zip(rows, games)):
        b = chess.Board()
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
            issues.append(f"pgn game {i} replay failed: {exc}")
        if g.headers.get("Result") != r["result"]:
            issues.append(f"pgn game {i} result mismatch")
        if g.headers.get("White") != r["white"] or g.headers.get("Black") != r["black"]:
            issues.append(f"pgn game {i} player mismatch")
        if g.headers.get("MaiaLevel") != r["maia_level"] or g.headers.get("NovaZeroVersion") != r["novazero_version"]:
            issues.append(f"pgn game {i} header mismatch")
        # opening prefix must match row opening and bank
        op = r["opening"].split()
        if [m.uci() for m in mvs[:len(op)]] != op:
            issues.append(f"pgn game {i} opening prefix mismatch")
    summaries = {}
    for s in SERIES:
        for lv in LEVELS:
            rs = by_sl.get((s, lv), [])
            if len(rs) != 100:
                issues.append(f"{s} maia{lv}: {len(rs)} rows != 100")
                continue
            if sorted(int(r["game"]) for r in rs) != list(range(1, 101)):
                issues.append(f"{s} maia{lv}: game ids not 1..100")
            if Counter(r["nova_color"] for r in rs) != {"white": 50, "black": 50}:
                issues.append(f"{s} maia{lv}: colors not 50/50")
            # pair openings: game i and i+50 same opening opposite colour
            for i in range(50):
                a, b_ = rs[i], rs[i + 50]
                if a["opening"] != b_["opening"] or a["nova_color"] == b_["nova_color"]:
                    issues.append(f"{s} maia{lv}: pair {i+1}/{i+51} broken")
                exp = " ".join(OPENING_BANK[i % 50])
                if a["opening"] != exp:
                    issues.append(f"{s} maia{lv}: opening {i+1} not frozen bank line")
            for r in rs:
                score = float(r["score_nova"])
                if r["nova_forfeit"] in ("True", True) or r["maia_forfeit"] in ("True", True):
                    issues.append(f"{s} maia{lv} game {r['game']}: forfeit")
                if int(r["nova_illegal_moves"]) or int(r["maia_illegal_moves"]):
                    issues.append(f"{s} maia{lv} game {r['game']}: illegal moves")
                if int(r["plies"]) > 120:
                    issues.append(f"{s} maia{lv} game {r['game']}: plies > 120")
                if score == 0.5:
                    exp_result = "1/2-1/2"
                else:
                    white_won = (score == 1.0) == (r["nova_color"] == "white")
                    exp_result = "1-0" if white_won else "0-1"
                if r["result"] != exp_result:
                    issues.append(f"{s} maia{lv} game {r['game']}: result/score mismatch")
            w = sum(float(r["score_nova"]) == 1.0 for r in rs)
            d = sum(float(r["score_nova"]) == 0.5 for r in rs)
            l = sum(float(r["score_nova"]) == 0.0 for r in rs)
            score = w + 0.5 * d
            elo, ci = maia_elo(score, len(rs))
            wg = [float(r["score_nova"]) for r in rs if r["nova_color"] == "white"]
            bg = [float(r["score_nova"]) for r in rs if r["nova_color"] == "black"]
            sp = RES / f"summary_{s}_maia{lv}.json"
            if not sp.exists():
                issues.append(f"missing summary {sp.name}")
                continue
            sm = json.loads(sp.read_text())
            ok = (sm["games"] == 100 and sm["wins"] == w and sm["draws"] == d and sm["losses"] == l
                  and abs(sm["score_pct"] - round(100 * score / len(rs), 2)) < 0.01
                  and abs(sm["elo_estimate"] - round(elo, 1)) < 0.2
                  and sm["nova_forfeits"] == 0 and sm["maia_forfeits"] == 0)
            if not ok:
                issues.append(f"{s} maia{lv}: summary does not reproduce from CSV")
            summaries[f"{s}_maia{lv}"] = {
                "games": len(rs), "wins": w, "draws": d, "losses": l,
                "score_pct": round(100 * score / len(rs), 2),
                "elo": round(elo, 1), "elo_ci95": [round(elo - ci, 1), round(elo + ci, 1)],
                "white_score_pct": round(100 * sum(wg) / len(wg), 2),
                "black_score_pct": round(100 * sum(bg) / len(bg), 2),
                "terminations": dict(Counter(r["termination"] for r in rs)),
                "summary_matches_csv": ok,
            }
    meta_files = sorted(RES.glob("MAIA_EXECUTION_METADATA*.json"))
    metas = []
    for mf in meta_files:
        try:
            metas.append({"file": mf.name, **json.loads(mf.read_text())})
        except Exception as exc:
            issues.append(f"metadata {mf.name} not valid JSON: {exc}")
    meta = {"series_filter": [m.get("series_filter") for m in metas],
            "nova_checkpoint_sha256": {}}
    for m in metas:
        meta["nova_checkpoint_sha256"].update(m.get("nova_checkpoint_sha256", {}))
    result = {
        "protocol": "phase13_legacy_maia_validation_v1",
        "out_dir": str(RES.relative_to(REPO)),
        "config": str((LEG / "config_legacy.yaml").relative_to(REPO)),
        "csv_rows": len(rows),
        "pgn_games": len(games),
        "pgn_legal_replays": legal,
        "series": SERIES,
        "levels": LEVELS,
        "expected_cells": len(expected_keys),
        "metadata_series_filter": meta.get("series_filter"),
        "metadata_nova_checkpoint_sha256": meta.get("nova_checkpoint_sha256"),
        "subsets": summaries,
        "issues": issues,
        "valid": len(issues) == 0,
    }
    (ROOT / "verification").mkdir(exist_ok=True)
    (ROOT / "verification/maia_legacy_verification.json").write_text(json.dumps(result, indent=1) + "\n")

    # comparison with the existing canonical phase13_candidate series (read-only)
    phase13 = {}
    for lv in (1100, 1300, 1500):
        p = REPO / f"benchmarks/maia/results/summary_phase13_candidate_maia{lv}.json"
        if p.exists():
            s = json.loads(p.read_text())
            phase13[lv] = {"wins": s["wins"], "draws": s["draws"], "losses": s["losses"],
                           "score_pct": s["score_pct"], "elo": s["elo_estimate"],
                           "elo_ci95": [s["elo_ci95_low"], s["elo_ci95_high"]]}

    md = ["# Legacy Maia series validation (Phase 13 remaining task)\n",
          "Protocol: frozen revision A (`benchmarks/maia/MAIA_BENCHMARK_PROTOCOL.md`), "
          "100 games/level, movetime 100 ms, max 120 plies, frozen 50-opening bank, seed 20261218, "
          "5 Maia levels (1100-1500). Run into an isolated output directory "
          f"`{str(RES.relative_to(REPO))}` via `{str((LEG / 'config_legacy.yaml').relative_to(REPO))}` "
          "so the canonical Phase 13 results remain untouched.\n",
          "| Series | Maia | W-D-L | Score % | Elo | 95% CI | White % | Black % |",
          "|---|---:|---|---:|---:|---|---:|---:|"]
    for s in SERIES:
        for lv in LEVELS:
            v = summaries.get(f"{s}_maia{lv}")
            if not v:
                md.append(f"| {s} | {lv} | MISSING | | | | | |")
                continue
            md.append(f"| {s} | {lv} | {v['wins']}-{v['draws']}-{v['losses']} | {v['score_pct']:.2f} | "
                      f"{v['elo']:+.1f} | [{v['elo_ci95'][0]:+.1f}, {v['elo_ci95'][1]:+.1f}] | "
                      f"{v['white_score_pct']:.1f} | {v['black_score_pct']:.1f} |")
    md.append("\nExisting canonical Phase 13 candidate series (unchanged, for reference):\n")
    md.append("| Series | Maia | W-D-L | Score % | Elo | 95% CI |")
    md.append("|---|---:|---|---:|---:|---|")
    for lv, v in phase13.items():
        md.append(f"| phase13_candidate | {lv} | {v['wins']}-{v['draws']}-{v['losses']} | "
                  f"{v['score_pct']:.2f} | {v['elo']:+.1f} | "
                  f"[{v['elo_ci95'][0]:+.1f}, {v['elo_ci95'][1]:+.1f}] |")
    md.append(f"\nVerification: {legal}/{len(rows)} PGN games replay legally; "
              f"issues={len(issues)}; valid={result['valid']}.")
    if issues:
        md.append("\nIssues:\n" + "\n".join(f"- {x}" for x in issues[:20]))
    (ROOT / "MAIA_LEGACY_VALIDATION.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "subsets"}, indent=1))
    print("issues:", len(issues), issues[:5])
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
