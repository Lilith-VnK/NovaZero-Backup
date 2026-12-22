"""Analyze the cumulative H128 vs H256 large gauntlet (6000 and 12000 nodes).

Combines the preserved 96-game baseline records with the new stage records,
validates pairing/color balance/no duplicate (opening, color) pairs, and writes
paired statistics (cluster bootstrap over opening pairs, paired z test,
color-separated, opening-family) at 200/400/600/800/1000 games per condition.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from experimental.phase13.tools.match_v2 import profile_elo_ci

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = REPO / "artifacts/phase13/completion/benchmarks"
STAGES = [200, 400, 600, 800, 1000]
B = 10000
SEED = 20261219

FAMILIES = {
    ("e2e4", "e7e5"): "1.e4 e5 (Open)",
    ("e2e4", "c7c5"): "1.e4 c5 (Sicilian)",
    ("e2e4", "e7e6"): "1.e4 e6 (French)",
    ("e2e4", "c7c6"): "1.e4 c6 (Caro-Kann)",
    ("e2e4", "d7d5"): "1.e4 d5 (Scandinavian)",
    ("e2e4", "g8f6"): "1.e4 Nf6 (Alekhine)",
    ("e2e4", "d7d6"): "1.e4 d6 (Pirc)",
    ("e2e4", "g7g6"): "1.e4 g6 (Modern)",
    ("e2e4", "b8c6"): "1.e4 Nc6",
    ("e2e4", "f7f5"): "1.e4 f5 (Latvian)",
    ("e2e4", "b7b6"): "1.e4 b6 (Owen)",
    ("d2d4", "d7d5"): "1.d4 d5 (Closed)",
    ("d2d4", "g8f6"): "1.d4 Nf6 (Indian)",
    ("d2d4", "e7e6"): "1.d4 e6",
    ("d2d4", "f7f5"): "1.d4 f5 (Dutch)",
    ("d2d4", "d7d6"): "1.d4 d6",
    ("d2d4", "g7g6"): "1.d4 g6",
    ("d2d4", "b8c6"): "1.d4 Nc6",
    ("d2d4", "c7c5"): "1.d4 c5 (Benoni)",
    ("c2c4", "e7e5"): "1.c4 e5 (English)",
    ("c2c4", "c7c5"): "1.c4 c5 (English)",
    ("c2c4", "g8f6"): "1.c4 Nf6 (English/Indian)",
    ("c2c4", "e7e6"): "1.c4 e6 (English)",
    ("g1f3", "g8f6"): "1.Nf3 Nf6 (Reti)",
    ("g1f3", "d7d5"): "1.Nf3 d5 (Reti)",
    ("g1f3", "c7c5"): "1.Nf3 c5 (Reti)",
    ("g1f3", "e7e6"): "1.Nf3 e6 (Reti)",
    ("b1c3", "e7e5"): "1.Nc3 e5 (Dunst)",
    ("b1c3", "d7d5"): "1.Nc3 d5 (Dunst)",
    ("d2d3", "e7e5"): "1.d3 e5 (Mieses/Kingside)",
    ("d2d3", "d7d5"): "1.d3 d5 (Mieses/London)",
    ("e2e3", "e7e5"): "1.e3 e5 (French-like)",
    ("e2e3", "d7d5"): "1.e3 d5 (Colle-like)",
    ("f2f4", "d7d5"): "1.f4 d5 (Bird)",
    ("f2f4", "g7g6"): "1.f4 g6 (Bird)",
    ("g2g3", "d7d5"): "1.g3 d5 (Hungarian)",
    ("b2b3", "e7e5"): "1.b3 e5 (Nimzo-Larsen)",
    ("b2b3", "d7d5"): "1.b3 d5 (Nimzo-Larsen)",
}


def family_of(line: str) -> str:
    m = line.split()
    if len(m) < 2:
        return "other"
    if (m[0], m[1]) in FAMILIES:
        return FAMILIES[(m[0], m[1])]
    b = chess.Board()
    try:
        s1 = b.san(chess.Move.from_uci(m[0]))
        b.push_uci(m[0])
        s2 = b.san(chess.Move.from_uci(m[1]))
    except Exception:
        return "other"
    if s1 in ("e4", "d4", "c4", "Nf3"):
        return f"1.{s1} other"
    return f"other 1.{s1} {s2}".strip()


def elo_of(p: float) -> float | None:
    if p <= 0.0 or p >= 1.0:
        return None
    return -400.0 * math.log10(1.0 / p - 1.0)


def paired_bootstrap(pair_scores: np.ndarray, rng: np.random.Generator, reps: int = B) -> dict:
    n = len(pair_scores)
    idx = rng.integers(0, n, size=(reps, n))
    means = pair_scores[idx].mean(axis=1)
    elos = np.array([elo_of(float(x)) if 0.0 < x < 1.0 else np.nan for x in means])
    elos_f = elos[np.isfinite(elos)]
    return {
        "reps": reps,
        "score_ci95": [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)],
        "elo_ci95": [round(float(np.percentile(elos_f, 2.5)), 1), round(float(np.percentile(elos_f, 97.5)), 1)]
        if len(elos_f) else None,
    }


def summarize(records: list[dict], rng: np.random.Generator) -> dict:
    n = len(records)
    w = sum(1 for r in records if r["score"] == 1.0)
    d = sum(1 for r in records if r["score"] == 0.5)
    l = sum(1 for r in records if r["score"] == 0.0)
    score = (w + 0.5 * d) / n
    elo = elo_of(score)
    pairs = defaultdict(list)
    for r in records:
        pairs[r["opening_global"]].append(r)
    pair_scores = np.array([sum(x["score"] for x in v) / len(v) for k, v in sorted(pairs.items())])
    npairs = len(pair_scores)
    mean_pair = float(pair_scores.mean())
    sd_pair = float(pair_scores.std(ddof=1)) if npairs > 1 else 0.0
    se_pair = sd_pair / math.sqrt(npairs) if npairs else 0.0
    z = (mean_pair - 0.5) / se_pair if se_pair > 0 else 0.0
    p_two = math.erfc(abs(z) / math.sqrt(2.0))
    boot = paired_bootstrap(pair_scores, rng)
    # naive binomial CI (games independent) for comparison
    se_naive = math.sqrt(score * (1 - score) / n)
    lo_n = max(1e-9, score - 1.96 * se_naive)
    hi_n = min(1 - 1e-9, score + 1.96 * se_naive)
    naive = {
        "elo_ci95": [round(elo_of(lo_n), 1), round(elo_of(hi_n), 1)],
        "score_ci95": [round(lo_n, 5), round(hi_n, 5)],
    }
    prof = profile_elo_ci(w, d, l)

    def color_stats(is_white: bool) -> dict:
        sub = [r for r in records if r["candidate_white"] == is_white]
        sw = sum(1 for r in sub if r["score"] == 1.0)
        sd = sum(1 for r in sub if r["score"] == 0.5)
        sl = sum(1 for r in sub if r["score"] == 0.0)
        p = (sw + 0.5 * sd) / len(sub) if sub else 0.0
        # cluster bootstrap over pairs: use the game of this color in each resampled pair
        vals = np.array([next(x["score"] for x in pairs[k] if x["candidate_white"] == is_white)
                         for k in sorted(pairs)])
        reps = 4000
        idx = rng.integers(0, len(vals), size=(reps, len(vals)))
        means = vals[idx].mean(axis=1)
        elos = np.array([elo_of(float(x)) if 0.0 < x < 1.0 else np.nan for x in means])
        elos_f = elos[np.isfinite(elos)]
        return {
            "games": len(sub), "wins": sw, "draws": sd, "losses": sl,
            "score": round(p, 5), "score_pct": round(100 * p, 2),
            "elo": round(elo_of(p), 1) if elo_of(p) is not None else None,
            "bootstrap_score_ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
            "bootstrap_elo_ci95": [round(float(np.percentile(elos_f, 2.5)), 1), round(float(np.percentile(elos_f, 97.5)), 1)]
            if len(elos_f) else None,
        }

    fam_groups = defaultdict(list)
    for k, v in pairs.items():
        fam_groups[family_of(v[0]["opening_line"])].append(v)
    families = {}
    for fam, vs in sorted(fam_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        a = np.array([sum(x["score"] for x in v) / len(v) for v in vs])
        p = float(a.mean())
        e = elo_of(p)
        ci = None
        if len(a) >= 5:
            reps = 2000
            idx = rng.integers(0, len(a), size=(reps, len(a)))
            means = a[idx].mean(axis=1)
            elos = np.array([elo_of(float(x)) if 0.0 < x < 1.0 else np.nan for x in means])
            elos_f = elos[np.isfinite(elos)]
            if len(elos_f):
                ci = [round(float(np.percentile(elos_f, 2.5)), 1), round(float(np.percentile(elos_f, 97.5)), 1)]
        games = [x for v in vs for x in v]
        families[fam] = {
            "pairs": len(a), "games": 2 * len(a),
            "wins": sum(1 for x in games if x["score"] == 1.0),
            "draws": sum(1 for x in games if x["score"] == 0.5),
            "losses": sum(1 for x in games if x["score"] == 0.0),
            "pair_mean_score": round(p, 5), "score_pct": round(100 * p, 2),
            "elo": round(e, 1) if e is not None else None,
            "bootstrap_elo_ci95": ci,
            "pairs_h128_won": int(np.sum(a == 1.0)), "pairs_split": int(np.sum(a == 0.5)),
            "pairs_h256_won": int(np.sum(a == 0.0)),
        }
    return {
        "games": n, "wins": w, "draws": d, "losses": l,
        "score": round(score, 5), "score_pct": round(100 * score, 2),
        "elo_standard_from_score": round(elo, 1) if elo is not None else None,
        "elo_ci95_paired_bootstrap": boot["elo_ci95"],
        "score_ci95_paired_bootstrap": boot["score_ci95"],
        "bootstrap_reps": B,
        "opening_pairs": npairs,
        "pair_score_mean": round(mean_pair, 5),
        "pair_score_sd": round(sd_pair, 5),
        "paired_z": round(z, 3),
        "paired_two_sided_p": float(f"{p_two:.4g}"),
        "significant_at_0.05_paired": bool(p_two < 0.05),
        "pairs_h128_won": int(np.sum(pair_scores == 1.0)),
        "pairs_split": int(np.sum(pair_scores == 0.5)),
        "pairs_h256_won": int(np.sum(pair_scores == 0.0)),
        "naive_games_independent_ci95": naive,
        "runner_profile_elo": prof,
        "by_color": {"candidate_white": color_stats(True), "candidate_black": color_stats(False)},
        "by_opening_family": families,
    }


def load_condition(tc: int) -> tuple[list[dict], dict]:
    base_path = BASE_DIR / f"hyb_h128_vs_kb1_h256_e12_nodes{tc}.json"
    base = json.loads(base_path.read_text())["records"]
    bank = json.loads((ROOT / "openings/openings_500.json").read_text())
    line_to_global = {tuple(l): i for i, l in enumerate(bank)}
    combined: list[dict] = []
    checks = {"baseline_reproduction_mismatches": None, "stages": {}, "issues": []}

    def add(rec, source, binary_expected):
        line = tuple(rec["opening"].split())
        g = rec.get("opening_global", line_to_global[line])
        combined.append({
            "game": len(combined),
            "source": source,
            "condition": f"nodes{tc}",
            "opening_global": int(g),
            "opening_line": rec["opening"],
            "candidate_white": bool(rec["candidate_white"]),
            "score": float(rec["score"]),
            "result": rec["result"],
            "termination": rec["termination"],
            "plies": rec["plies"],
            "binary_candidate_sha256": rec["engine_meta"]["cand"]["binary_sha256"],
            "binary_opponent_sha256": rec["engine_meta"]["opp"]["binary_sha256"],
            "candidate_evalfile": rec["engine_meta"]["cand"]["options"]["EvalFile"]["default"],
            "opponent_evalfile": rec["engine_meta"]["opp"]["options"]["EvalFile"]["default"],
        })

    for r in base:
        add(r, "baseline_96", None)
    stage1_path = ROOT / f"raw/{tc}/stage1_200.json"
    stage1 = json.loads(stage1_path.read_text())["records"]
    mism = 0
    for a, b in zip(base, stage1[:96]):
        keys = ("opening_index", "opening", "candidate_white", "moves", "result", "termination", "score", "plies")
        if any(a[k] != b[k] for k in keys):
            mism += 1
    checks["baseline_reproduction_mismatches"] = mism
    if mism:
        checks["issues"].append(f"stage1 reproduction mismatches: {mism}")
    for r in stage1[96:200]:
        add(r, "stage1_continuation", None)
    checks["stages"]["stage1"] = {"games_added": 104, "reproduces_baseline_96": mism == 0}
    for st in range(2, 6):
        p = ROOT / f"raw/{tc}/stage{st}_200.json"
        recs = json.loads(p.read_text())["records"]
        if len(recs) != 200:
            checks["issues"].append(f"stage{st} has {len(recs)} games")
        for r in recs:
            line = tuple(r["opening"].split())
            if line not in line_to_global:
                checks["issues"].append(f"stage{st} opening not in 500 bank")
                continue
            g = line_to_global[line]
            if not (100 + (st - 2) * 100 <= g < 100 + (st - 1) * 100):
                checks["issues"].append(f"stage{st} opening {g} outside expected range")
            r["opening_global"] = g
            add(r, f"stage{st}", None)
        checks["stages"][f"stage{st}"] = {"games_added": len(recs)}
    # integrity checks
    pair_map = defaultdict(list)
    for r in combined:
        pair_map[r["opening_global"]].append(r)
    if len(combined) != 1000:
        checks["issues"].append(f"combined games {len(combined)} != 1000")
    if len(pair_map) != 500:
        checks["issues"].append(f"opening pairs {len(pair_map)} != 500")
    for g, v in pair_map.items():
        if sorted(x["candidate_white"] for x in v) != [False, True]:
            checks["issues"].append(f"opening {g} colors unbalanced")
        if len({x["opening_line"] for x in v}) != 1:
            checks["issues"].append(f"opening {g} line mismatch")
    keys = [(r["opening_global"], r["candidate_white"]) for r in combined]
    if len(set(keys)) != len(keys):
        checks["issues"].append("duplicate (opening, color) pairs found")
    if sum(1 for r in combined if r["candidate_white"]) != 500:
        checks["issues"].append("color totals not 500/500")
    return combined, checks


def main() -> int:
    out = {"protocol": "h128_vs_h256_large_gauntlet_analysis_v1", "conditions": {}}
    rng = np.random.default_rng(SEED)
    for tc in (6000, 12000):
        combined, checks = load_condition(tc)
        (ROOT / f"stats/combined_records_{tc}.json").write_text(json.dumps(combined, indent=1) + "\n")
        stage_results = {}
        for k in STAGES:
            sub = combined[:k]
            stage_results[str(k)] = summarize(sub, rng)
        cond = {
            "condition": f"nodes{tc}",
            "time_control": f"nodes:{tc}",
            "max_plies": 200,
            "openings": "phase13_100 for games 1-200; +400 generated legal openings (500 total) for games 201-1000",
            "integrity_checks": checks,
            "stages": stage_results,
        }
        out["conditions"][str(tc)] = cond
        (ROOT / f"stats/stage_stats_{tc}.json").write_text(json.dumps(cond, indent=1) + "\n")
        print(f"=== nodes{tc} integrity: {checks['issues'] or 'OK'} ===")
        for k in STAGES:
            s = stage_results[str(k)]
            print(f"  {k:4d} games: W/D/L {s['wins']}/{s['draws']}/{s['losses']} "
                  f"score {s['score_pct']:.2f}% elo {s['elo_standard_from_score']} "
                  f"pairedCI {s['elo_ci95_paired_bootstrap']} p={s['paired_two_sided_p']}")

    primary = out["conditions"]["6000"]["stages"]["1000"]
    elo_lo, elo_hi = primary["elo_ci95_paired_bootstrap"]
    if primary["significant_at_0.05_paired"] and elo_lo > 0:
        verdict = "h128_significantly_stronger"
        recommend = "exp_hyb_h128"
    elif primary["significant_at_0.05_paired"] and elo_hi < 0:
        verdict = "h256_significantly_stronger"
        recommend = "exp_kb1_h256_e12"
    else:
        verdict = "inconclusive"
        recommend = None
    other = out["conditions"]["12000"]["stages"]["1000"]
    out["decision"] = {
        "primary_condition": "nodes6000",
        "primary_games": 1000,
        "primary_verdict": verdict,
        "recommended_candidate": recommend,
        "promotion_performed": False,
        "official_release_untouched": "release/NovaZero2_GMStyle/",
        "notes": "No automatic promotion; decision is a recommendation only.",
        "secondary_condition_12000": {
            "elo": other["elo_standard_from_score"],
            "elo_ci95": other["elo_ci95_paired_bootstrap"],
            "p": other["paired_two_sided_p"],
        },
    }
    (ROOT / "stats/decision.json").write_text(json.dumps(out["decision"], indent=1) + "\n")
    print("decision:", verdict, "recommend:", recommend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
