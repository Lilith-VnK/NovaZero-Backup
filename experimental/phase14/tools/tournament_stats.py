"""Statistics for the Phase 14 all-vs-all round-robin tournament.

Implements paired-opening analysis, score/Elo conversion, Bradley-Terry
ratings fitted with the MM algorithm, opening-cluster bootstrap confidence
intervals, two-sided paired tests and Holm-Bonferroni correction.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import numpy as np

ELO_SCALE = 400.0
ELO_CLAMP = 1500.0


def clamp_score(p: float, n_games: int) -> float:
    p = float(p)
    eps = 1.0 / (2.0 * max(n_games, 1) + 2.0)
    return min(1.0 - eps, max(eps, p))


def elo_from_score(p: float, n_games: int = 100) -> float:
    p = clamp_score(p, n_games)
    return ELO_SCALE * math.log10(p / (1.0 - p))


def score_pct(points: float, games: int) -> float:
    return 100.0 * points / games if games else 0.0


def game_score_for(game: dict, model_id: str) -> float:
    white = game["white"]
    black = game["black"]
    result = game["result"]
    if model_id == white:
        return {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[result]
    if model_id == black:
        return {"1-0": 0.0, "1/2-1/2": 0.5, "0-1": 1.0}[result]
    raise ValueError(f"model {model_id} not in game {game.get('game_id')}")


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def two_sided_p_from_z(z: float) -> float:
    return 2.0 * (1.0 - normal_cdf(abs(z)))


def overall_model_stats(games: Iterable[dict], models: list[str]) -> dict:
    out = {}
    for m in models:
        out[m] = {
            "games": 0, "wins": 0, "draws": 0, "losses": 0, "points": 0.0,
            "white_games": 0, "white_wins": 0, "white_draws": 0, "white_losses": 0,
            "white_points": 0.0,
            "black_games": 0, "black_wins": 0, "black_draws": 0, "black_losses": 0,
            "black_points": 0.0,
            "illegal_moves": 0, "crashes": 0, "time_forfeits": 0,
            "terminations": {},
            "game_duration_s_total": 0.0,
            "plies_total": 0,
            "think_ms_total": 0.0, "move_count_total": 0,
            "nodes_total": 0.0, "nodes_moves_total": 0,
            "games_with_summary": 0,
        }
    for g in games:
        res = g["result"]
        term = g.get("termination", "unknown")
        summary = g.get("summary") or {}
        for m in (g["white"], g["black"]):
            if m not in out:
                continue
            s = out[m]
            color = "white" if m == g["white"] else "black"
            pts = game_score_for(g, m)
            s["games"] += 1
            s["points"] += pts
            s["game_duration_s_total"] += float(g.get("duration_s", 0.0))
            s["plies_total"] += int(g.get("plies", 0))
            s["terminations"][term] = s["terminations"].get(term, 0) + 1
            if pts == 1.0:
                s["wins"] += 1
                s[f"{color}_wins"] += 1
            elif pts == 0.5:
                s["draws"] += 1
                s[f"{color}_draws"] += 1
            else:
                s["losses"] += 1
                s[f"{color}_losses"] += 1
            s[f"{color}_games"] += 1
            s[f"{color}_points"] += pts
            think = float(summary.get(f"{color}_think_ms", 0.0))
            mcnt = int(summary.get(f"{color}_move_count", 0))
            nodes = float(summary.get(f"{color}_nodes", 0.0))
            ncnt = int(summary.get(f"{color}_nodes_move_count", 0))
            s["think_ms_total"] += think
            s["move_count_total"] += mcnt
            s["nodes_total"] += nodes
            s["nodes_moves_total"] += ncnt
            if summary:
                s["games_with_summary"] += 1
            if g.get("illegal_by") == m:
                s["illegal_moves"] += 1
            if g.get("crash_by") == m:
                s["crashes"] += 1
            if g.get("time_forfeit_by") == m:
                s["time_forfeits"] += 1
    for m, s in out.items():
        n = s["games"]
        s["score_pct"] = score_pct(s["points"], n)
        s["white_score_pct"] = score_pct(s["white_points"], s["white_games"])
        s["black_score_pct"] = score_pct(s["black_points"], s["black_games"])
        s["win_rate_pct"] = score_pct(s["wins"], n)
        s["draw_rate_pct"] = score_pct(s["draws"], n)
        s["avg_plies"] = s["plies_total"] / n if n else 0.0
        s["avg_game_duration_s"] = s["game_duration_s_total"] / n if n else 0.0
        s["avg_thinking_ms_per_move"] = (
            s["think_ms_total"] / s["move_count_total"] if s["move_count_total"] else 0.0
        )
        s["avg_nodes_per_move"] = (
            s["nodes_total"] / s["nodes_moves_total"] if s["nodes_moves_total"] else 0.0
        )
    return out


def pairing_games(games: Iterable[dict], model_a: str, model_b: str) -> list[dict]:
    pair = {model_a, model_b}
    return [g for g in games if {g["white"], g["black"]} == pair]


def _cluster_diffs(pair_games: list[dict], model_a: str) -> dict[int, tuple[float, float]]:
    """Per-opening clusters: opening_idx -> (sum of model_a points, games)."""
    clusters: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for g in pair_games:
        idx = int(g["opening_idx"])
        clusters[idx][0] += game_score_for(g, model_a)
        clusters[idx][1] += 1.0
    return {k: (v[0], v[1]) for k, v in clusters.items()}


def paired_analysis(
    pair_games: list[dict],
    model_a: str,
    model_b: str,
    resamples: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired-opening comparison of model_a vs model_b (A - B score difference)."""
    clusters = _cluster_diffs(pair_games, model_a)
    n_games = len(pair_games)
    if n_games == 0:
        return {
            "games": 0, "wins_a": 0, "draws": 0, "losses_a": 0,
            "points_a": 0.0, "points_b": 0.0, "score_pct_a": None,
            "score_diff": None, "score_diff_ci95": [None, None],
            "elo_diff": None, "elo_diff_ci95": [None, None],
            "p_value": None, "z": None, "opening_clusters": 0,
        }
    points_a = sum(game_score_for(g, model_a) for g in pair_games)
    wins_a = sum(1 for g in pair_games if game_score_for(g, model_a) == 1.0)
    draws = sum(1 for g in pair_games if game_score_for(g, model_a) == 0.5)
    losses_a = sum(1 for g in pair_games if game_score_for(g, model_a) == 0.0)
    score_a = points_a / n_games
    diffs = np.array(
        [pts / cnt - 0.5 for pts, cnt in clusters.values()], dtype=float
    )
    n_clusters = len(diffs)
    observed_diff = float(np.mean(diffs)) if n_clusters else 0.0
    rng = np.random.default_rng(seed)
    if n_clusters:
        idx = rng.integers(0, n_clusters, size=(resamples, n_clusters))
        boot = diffs[idx].mean(axis=1)
    else:
        boot = np.zeros(resamples)
    lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    diff_ci = [float(np.percentile(boot, lo_q)), float(np.percentile(boot, hi_q))]
    elo_obs = elo_from_score(score_a, n_games)
    boot_score = np.clip(0.5 + boot, 1e-4, 1.0 - 1e-4)
    boot_elo = ELO_SCALE * np.log10(boot_score / (1.0 - boot_score))
    elo_ci = [float(np.percentile(boot_elo, lo_q)), float(np.percentile(boot_elo, hi_q))]
    if n_clusters > 1:
        se = float(np.std(diffs, ddof=1) / math.sqrt(n_clusters))
    else:
        se = 0.0
    if se > 0:
        z = observed_diff / se
        p = two_sided_p_from_z(z)
    else:
        z = None
        p = 1.0 if abs(observed_diff) < 1e-12 else 0.0
    # White/black performance for A and B
    def color_split(model: str, color: str) -> dict:
        sel = [g for g in pair_games if g[color] == model]
        n = len(sel)
        pts = sum(game_score_for(g, model) for g in sel)
        w = sum(1 for g in sel if game_score_for(g, model) == 1.0)
        d = sum(1 for g in sel if game_score_for(g, model) == 0.5)
        l = sum(1 for g in sel if game_score_for(g, model) == 0.0)
        return {"games": n, "wins": w, "draws": d, "losses": l,
                "points": pts, "score_pct": score_pct(pts, n)}

    def search_cost(model: str) -> dict:
        ms_total = 0.0
        n_ms = 0.0
        nodes_total = 0.0
        n_nodes = 0.0
        for g in pair_games:
            summary = g.get("summary") or {}
            color = "white" if g["white"] == model else "black"
            ms_total += float(summary.get(f"{color}_think_ms", 0.0))
            n_ms += float(summary.get(f"{color}_move_count", 0.0))
            nodes_total += float(summary.get(f"{color}_nodes", 0.0))
            n_nodes += float(summary.get(f"{color}_nodes_move_count", 0.0))
        return {
            "avg_move_ms": ms_total / n_ms if n_ms else None,
            "avg_nodes_per_move": nodes_total / n_nodes if n_nodes else None,
        }

    return {
        "games": n_games,
        "wins_a": wins_a, "draws": draws, "losses_a": losses_a,
        "points_a": points_a, "points_b": n_games - points_a,
        "score_pct_a": 100.0 * score_a,
        "score_diff": observed_diff,
        "score_diff_ci95": diff_ci,
        "elo_diff": elo_obs,
        "elo_diff_ci95": elo_ci,
        "p_value": p,
        "z": z,
        "opening_clusters": n_clusters,
        "white": {model_a: color_split(model_a, "white"), model_b: color_split(model_b, "white")},
        "black": {model_a: color_split(model_a, "black"), model_b: color_split(model_b, "black")},
        "search_cost": {model_a: search_cost(model_a), model_b: search_cost(model_b)},
    }


def _matrix_from_games(games: list[dict], models: list[str], openings: int = 100):
    index = {m: i for i, m in enumerate(models)}
    n = len(models)
    N = np.zeros((openings, n, n), dtype=float)
    W = np.zeros((openings, n, n), dtype=float)
    for g in games:
        oi = int(g["opening_idx"])
        if oi < 0 or oi >= openings:
            continue
        wi, bi = index[g["white"]], index[g["black"]]
        si = game_score_for(g, g["white"])
        N[oi, wi, bi] += 1.0
        N[oi, bi, wi] += 1.0
        W[oi, wi, bi] += si
        W[oi, bi, wi] += 1.0 - si
    return N, W


def fit_bradley_terry_from_arrays(N: np.ndarray, W: np.ndarray, max_iter: int = 5000,
                                  tol: float = 1e-9) -> dict:
    """MM algorithm for Bradley-Terry with fractional (draw = 0.5) scores.

    N[i, j] = games between i and j, W[i, j] = points scored by i vs j.
    Returns mean-centred Elo ratings (400-scale).
    """
    n = N.shape[0]
    total_games = N.sum(axis=1)
    wins = W.sum(axis=1)
    active = total_games > 0
    floor = 1e-9
    bounded_low = active & (wins <= floor)
    bounded_high = active & (total_games - wins <= floor)
    regular = active & ~bounded_low & ~bounded_high
    norm_mask = regular if regular.any() else active
    r = np.ones(n, dtype=float)
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        denom = (N / (r[:, None] + r[None, :])).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_new = np.where(denom > 0, np.maximum(wins, floor) / denom, r)
        r_new = np.where(active, r_new, 1.0)
        r_new[bounded_low] = 1e-6
        r_new[bounded_high] = 1e6
        r_new = np.maximum(r_new, 1e-12)
        if norm_mask.any():
            log_g = float(np.mean(np.log(r_new[norm_mask])))
            r_new = r_new / math.exp(log_g)
        if regular.any():
            delta = float(np.max(np.abs(
                np.log(r_new[regular]) - np.log(np.maximum(r[regular], 1e-12))
            )))
        else:
            delta = 0.0
        if delta < tol:
            r = r_new
            converged = True
            break
        r = r_new
    elo = ELO_SCALE * np.log10(np.maximum(r, 1e-12))
    centre_mask = norm_mask if norm_mask.any() else active
    if centre_mask.any():
        elo = elo - float(np.mean(elo[centre_mask]))
    elo = np.clip(elo, -ELO_CLAMP, ELO_CLAMP)
    return {
        "elo": elo,
        "r": r,
        "iters": iters,
        "converged": converged,
        "bounded_low": bounded_low,
        "bounded_high": bounded_high,
    }


def bradley_terry_ratings(games: list[dict], models: list[str], openings: int = 100) -> dict:
    N, W = _matrix_from_games(games, models, openings)
    fit = fit_bradley_terry_from_arrays(N.sum(axis=0), W.sum(axis=0))
    return {
        "ratings": {m: float(fit["elo"][i]) for i, m in enumerate(models)},
        "converged": fit["converged"],
        "iters": fit["iters"],
        "bounded_low": [models[i] for i in range(len(models)) if fit["bounded_low"][i]],
        "bounded_high": [models[i] for i in range(len(models)) if fit["bounded_high"][i]],
    }


def bootstrap_bradley_terry(
    games: list[dict],
    models: list[str],
    resamples: int = 2000,
    seed: int = 0,
    openings: int = 100,
    alpha: float = 0.05,
) -> dict:
    """Opening-cluster bootstrap CI for Bradley-Terry Elo ratings."""
    N, W = _matrix_from_games(games, models, openings)
    n = len(models)
    rng = np.random.default_rng(seed)
    samples = np.zeros((resamples, n), dtype=float)
    point = fit_bradley_terry_from_arrays(N.sum(axis=0), W.sum(axis=0))["elo"]
    for b in range(resamples):
        idx = rng.integers(0, openings, size=openings)
        Nb = N[idx].sum(axis=0)
        Wb = W[idx].sum(axis=0)
        fit = fit_bradley_terry_from_arrays(Nb, Wb)
        elo = fit["elo"].copy()
        # Models with no resampled games keep the point estimate.
        no_games = Nb.sum(axis=1) == 0
        elo[no_games] = point[no_games]
        samples[b] = elo
    lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    ci = {}
    for i, m in enumerate(models):
        ci[m] = [float(np.percentile(samples[:, i], lo_q)),
                 float(np.percentile(samples[:, i], hi_q))]
    return {"ci95": ci, "samples": samples}


def holm_bonferroni(pvalues: dict[str, float | None], alpha: float = 0.05) -> dict:
    items = [(k, (1.0 if v is None else float(v))) for k, v in pvalues.items()]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * p)
        running = max(running, val)
        adjusted[k] = running
    return {
        k: {"p_raw": pvalues[k], "p_holm": adjusted[k],
            "significant": adjusted[k] < alpha}
        for k in pvalues
    }


def wilson_interval(successes: float, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = successes / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def evaluate_extension(
    pair_games: list[dict],
    model_a: str,
    model_b: str,
    resamples: int,
    seed: int,
    abs_elo_below: float = 35.0,
    ci_width_above: float = 100.0,
) -> dict:
    """Pre-registered adaptive extension rule after the base 100 games."""
    pa = paired_analysis(pair_games, model_a, model_b, resamples=resamples, seed=seed)
    if pa["games"] == 0:
        return {"extend": False, "reason": "no base games", "analysis": pa}
    ci_lo, ci_hi = pa["elo_diff_ci95"]
    reasons = []
    if pa["score_diff_ci95"][0] <= 0.0 <= pa["score_diff_ci95"][1]:
        reasons.append("score_diff_ci95_includes_zero")
    if abs(pa["elo_diff"]) < abs_elo_below:
        reasons.append(f"abs_elo_diff_below_{abs_elo_below:g}")
    if (ci_hi - ci_lo) > ci_width_above:
        reasons.append(f"elo_ci_width_above_{ci_width_above:g}")
    return {
        "extend": bool(reasons),
        "reasons": reasons,
        "reason": ";".join(reasons) if reasons else "pairing_decided",
        "analysis": {
            "games": pa["games"], "score_pct_a": pa["score_pct_a"],
            "elo_diff": pa["elo_diff"], "elo_diff_ci95": pa["elo_diff_ci95"],
            "score_diff": pa["score_diff"], "score_diff_ci95": pa["score_diff_ci95"],
            "p_value": pa["p_value"],
        },
    }


def build_pairwise_tables(
    games: list[dict],
    models: list[str],
    resamples: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
    openings: int = 100,
) -> dict:
    """Pairwise summaries, p-values with Holm correction and score matrix."""
    pairs = {}
    pvalues = {}
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a, b = models[i], models[j]
            pg = pairing_games(games, a, b)
            key = f"{a}|{b}"
            res = paired_analysis(pg, a, b, resamples=resamples, seed=seed, alpha=alpha)
            pairs[key] = {"model_a": a, "model_b": b, **res}
            pvalues[key] = res["p_value"]
    holm = holm_bonferroni(pvalues, alpha=alpha)
    for key, h in holm.items():
        pairs[key]["p_holm"] = h["p_holm"]
        pairs[key]["significant_after_holm"] = h["significant"]
        res = pairs[key]
        if res["games"] and res["elo_diff"] is not None:
            res["stronger"] = (
                res["model_a"] if res["elo_diff"] > 0 else
                (res["model_b"] if res["elo_diff"] < 0 else None)
            )
        else:
            res["stronger"] = None
    matrix_score = {a: {b: None for b in models} for a in models}
    matrix_wdl = {a: {b: "0-0-0" for b in models} for a in models}
    matrix_elo = {a: {b: None for b in models} for a in models}
    for key, res in pairs.items():
        a, b = res["model_a"], res["model_b"]
        if res["games"]:
            matrix_score[a][b] = res["score_pct_a"]
            matrix_score[b][a] = 100.0 - res["score_pct_a"]
            matrix_wdl[a][b] = f"{res['wins_a']}-{res['draws']}-{res['losses_a']}"
            matrix_wdl[b][a] = f"{res['losses_a']}-{res['draws']}-{res['wins_a']}"
            matrix_elo[a][b] = res["elo_diff"]
            matrix_elo[b][a] = -res["elo_diff"] if res["elo_diff"] is not None else None
    return {
        "pairs": pairs,
        "holm": holm,
        "score_matrix": matrix_score,
        "wdl_matrix": matrix_wdl,
        "elo_matrix": matrix_elo,
    }
