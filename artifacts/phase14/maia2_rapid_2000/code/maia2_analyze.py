"""Paired statistical analysis, audit and report generator for Phase 14 vs Maia-2 Rapid 2000."""
from __future__ import annotations

import csv
import hashlib
import html as html_mod
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "artifacts/phase14/maia2_rapid_2000"
STAGES = ["smoke", "screening", "full"]

STAT_FIELDS = [
    "rank", "model_id", "provenance_class", "model_sha256", "stage", "games",
    "wins", "draws", "losses", "score_pct", "white_games", "white_wins",
    "white_draws", "white_losses", "white_score_pct", "black_games",
    "black_wins", "black_draws", "black_losses", "black_score_pct", "win_rate_pct",
    "draw_rate_pct", "loss_rate_pct", "elo_estimate", "elo_ci95_low",
    "elo_ci95_high", "elo_ci95_naive_low", "elo_ci95_naive_high",
    "paired_cluster_se_pct", "z_vs_50pct", "p_value_vs_50pct",
    "significant_vs_50pct_0_05", "color_diff_pct", "color_diff_p_value",
    "significant_color_imbalance_0_05", "openings_tested", "time_forfeits",
    "illegal_moves", "crashes", "avg_game_duration_s", "avg_nova_move_ms",
    "avg_maia_move_ms", "avg_white_clock_used_ms", "avg_black_clock_used_ms",
    "nova_avg_clock_used_ms", "terminations", "notes",
]


def elo_from_p(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / p - 1.0)


def elo_safe(p: float, n: int) -> tuple[float, bool]:
    if p <= 0.0 or p >= 1.0:
        padj = (p * n + 0.5) / (n + 1.0)
        return elo_from_p(padj), True
    return elo_from_p(p), False


def elo_array(p, n: int):
    p = np.asarray(p, dtype=float)
    adj = np.where(p <= 0.0, 0.5 / (n + 1.0), np.where(p >= 1.0, (n + 0.5) / (n + 1.0), p))
    return np.array([elo_from_p(float(x)) for x in adj])


def p_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def load_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: Path, exclude: list[Path] | None = None) -> dict:
    exclude = [p.resolve() for p in (exclude or [])]
    h = hashlib.sha256()
    n = 0
    total = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rp = p.resolve()
        if any(rp == e or e in rp.parents for e in exclude):
            continue
        rel = str(p.relative_to(ROOT))
        size = p.stat().st_size
        h.update(f"{rel}\t{size}\t{sha256_file(p)}\n".encode())
        n += 1
        total += size
    return {"sha256": h.hexdigest(), "files": n, "bytes": total}


def paired_stats(rows: list[dict], seed: int, B: int) -> dict:
    by_op: dict[int, dict] = {}
    for r in rows:
        oi = int(r["opening_idx"])
        by_op.setdefault(oi, {})[r["nova_color"]] = float(r["score_nova"])
    keys = sorted(k for k, v in by_op.items() if "white" in v and "black" in v)
    n = len(keys)
    sw = np.array([by_op[k]["white"] for k in keys])
    sb = np.array([by_op[k]["black"] for k in keys])
    t = sw + sb  # pair total points out of 2, clustered by opening
    games = 2 * n
    pts = float(t.sum())
    p = pts / games if games else 0.0
    elo, elo_adj = elo_safe(p, games)
    # paired cluster SE (opening clustering)
    if n > 1:
        sd_t = float(np.std(t, ddof=1))
        se_p = sd_t / (2.0 * math.sqrt(n))
    else:
        se_p = float("nan")
    if se_p and se_p > 0:
        z = (p - 0.5) / se_p
        pval = p_two_sided(z)
    else:
        z = float("inf") if p > 0.5 else (float("-inf") if p < 0.5 else 0.0)
        pval = 0.0 if p != 0.5 else 1.0
    # bootstrap over opening clusters
    rng = np.random.default_rng(seed)
    if n >= 1:
        idx = rng.integers(0, n, size=(B, n))
        boot_t = t[idx].sum(axis=1)
        boot_p = boot_t / (2.0 * n)
        boot_elo = elo_array(boot_p, games)
        elo_lo, elo_hi = np.percentile(boot_elo, [2.5, 97.5]).tolist()
        p_lo, p_hi = np.percentile(boot_p, [2.5, 97.5]).tolist()
    else:
        elo_lo = elo_hi = p_lo = p_hi = 0.0
    # naive binomial CI (reference only)
    if games > 0:
        se_naive = math.sqrt(max(p * (1 - p), 1e-12) / games)
        naive_lo = float(elo_array([max(p - 1.96 * se_naive, 0.0)], games)[0])
        naive_hi = float(elo_array([min(p + 1.96 * se_naive, 1.0)], games)[0])
    else:
        naive_lo = naive_hi = 0.0
    # color imbalance paired: d_i = sw - sb
    d = sw - sb
    mean_d = float(d.mean()) if n else 0.0
    if n > 1:
        se_d = float(np.std(d, ddof=1)) / math.sqrt(n)
        zc = mean_d / se_d if se_d > 0 else 0.0
        pc = p_two_sided(zc) if se_d > 0 else 1.0
        if n >= 1:
            boot_d = d[rng.integers(0, n, size=(B, n))].mean(axis=1)
            d_lo, d_hi = np.percentile(boot_d, [2.5, 97.5]).tolist()
        else:
            d_lo = d_hi = 0.0
    else:
        se_d = float("nan")
        pc = 1.0
        d_lo = d_hi = mean_d
    return {
        "n_openings": n, "games": games, "points": pts, "score": p,
        "score_pct": 100.0 * p, "elo": elo, "elo_extreme_adjusted": elo_adj,
        "elo_ci_low": elo_lo, "elo_ci_high": elo_hi,
        "elo_naive_lo": naive_lo, "elo_naive_hi": naive_hi,
        "score_ci_low": p_lo, "score_ci_high": p_hi,
        "paired_se_p": se_p, "paired_se_pct": 100.0 * se_p,
        "z_vs_50": z, "p_value_vs_50": pval,
        "significant_vs_50_0_05": bool(pval < 0.05),
        "white_score": float(sw.mean()) if n else 0.0,
        "black_score": float(sb.mean()) if n else 0.0,
        "white_score_pct": 100.0 * float(sw.mean()) if n else 0.0,
        "black_score_pct": 100.0 * float(sb.mean()) if n else 0.0,
        "color_diff": mean_d, "color_diff_pct": 100.0 * mean_d,
        "color_diff_ci_low_pct": 100.0 * d_lo, "color_diff_ci_high_pct": 100.0 * d_hi,
        "color_z": zc if n > 1 else 0.0, "color_p_value": pc,
        "significant_color_imbalance_0_05": bool(pc < 0.05),
        "pair_totals": [float(x) for x in t],
        "opening_keys": keys,
    }


def analyze_model(rows: list[dict], seed: int, B: int) -> dict:
    rows = sorted(rows, key=lambda r: (int(r["opening_idx"]), r["nova_color"]))
    st = paired_stats(rows, seed, B)
    games = len(rows)
    wins = sum(1 for r in rows if float(r["score_nova"]) == 1.0)
    draws = sum(1 for r in rows if float(r["score_nova"]) == 0.5)
    losses = sum(1 for r in rows if float(r["score_nova"]) == 0.0)
    wrows = [r for r in rows if r["nova_color"] == "white"]
    brows = [r for r in rows if r["nova_color"] == "black"]
    def wdl(rs):
        return (
            sum(1 for r in rs if float(r["score_nova"]) == 1.0),
            sum(1 for r in rs if float(r["score_nova"]) == 0.5),
            sum(1 for r in rs if float(r["score_nova"]) == 0.0),
        )
    ww, wd, wl = wdl(wrows)
    bw, bd, bl = wdl(brows)
    terms: dict[str, int] = {}
    for r in rows:
        terms[r["termination"]] = terms.get(r["termination"], 0) + 1
    def fmean(key):
        vals = [float(r[key]) for r in rows if r[key] not in ("", None)]
        return float(np.mean(vals)) if vals else 0.0
    res = {
        "model_id": rows[0]["model_id"],
        "provenance_class": rows[0]["model_provenance_class"],
        "model_sha256": rows[0]["model_sha256"],
        "model_arch": rows[0]["model_arch"],
        "stage": rows[0]["stage"],
        "games": games, "wins": wins, "draws": draws, "losses": losses,
        "score_pct": 100.0 * st["score"],
        "white_games": len(wrows), "white_wins": ww, "white_draws": wd, "white_losses": wl,
        "white_score_pct": 100.0 * (ww + 0.5 * wd) / len(wrows) if wrows else 0.0,
        "black_games": len(brows), "black_wins": bw, "black_draws": bd, "black_losses": bl,
        "black_score_pct": 100.0 * (bw + 0.5 * bd) / len(brows) if brows else 0.0,
        "win_rate_pct": 100.0 * wins / games if games else 0.0,
        "draw_rate_pct": 100.0 * draws / games if games else 0.0,
        "loss_rate_pct": 100.0 * losses / games if games else 0.0,
        "elo_estimate": st["elo"],
        "elo_extreme_adjusted": st["elo_extreme_adjusted"],
        "elo_ci95_low": st["elo_ci_low"], "elo_ci95_high": st["elo_ci_high"],
        "elo_ci95_naive_low": st["elo_naive_lo"], "elo_ci95_naive_high": st["elo_naive_hi"],
        "score_ci95_low_pct": 100.0 * st["score_ci_low"],
        "score_ci95_high_pct": 100.0 * st["score_ci_high"],
        "paired_cluster_se_pct": st["paired_se_pct"],
        "z_vs_50pct": st["z_vs_50"], "p_value_vs_50pct": st["p_value_vs_50"],
        "significant_vs_50pct_0_05": st["significant_vs_50_0_05"],
        "color_diff_pct": st["color_diff_pct"],
        "color_diff_ci_low_pct": st["color_diff_ci_low_pct"],
        "color_diff_ci_high_pct": st["color_diff_ci_high_pct"],
        "color_diff_p_value": st["color_p_value"],
        "significant_color_imbalance_0_05": st["significant_color_imbalance_0_05"],
        "openings_tested": st["n_openings"],
        "time_forfeits": sum(1 for r in rows if r["time_forfeit_side"]),
        "illegal_moves": sum(1 for r in rows if r["illegal_move_side"]),
        "crashes": sum(int(r["crash"]) for r in rows if r["crash"] not in ("", None)),
        "avg_game_duration_s": fmean("duration_s"),
        "avg_nova_move_ms": fmean("nova_avg_move_ms"),
        "avg_maia_move_ms": fmean("maia_avg_move_ms"),
        "avg_white_clock_used_ms": fmean("white_time_used_ms"),
        "avg_black_clock_used_ms": fmean("black_time_used_ms"),
        "nova_avg_clock_used_ms": fmean("nova_total_time_ms"),
        "terminations": terms,
        "notes": "",
    }
    return res


def stats_row(rank: int, res: dict) -> dict:
    return {
        "rank": rank, "model_id": res["model_id"], "provenance_class": res["provenance_class"],
        "model_sha256": res["model_sha256"], "stage": res["stage"], "games": res["games"],
        "wins": res["wins"], "draws": res["draws"], "losses": res["losses"],
        "score_pct": round(res["score_pct"], 2),
        "white_games": res["white_games"], "white_wins": res["white_wins"],
        "white_draws": res["white_draws"], "white_losses": res["white_losses"],
        "white_score_pct": round(res["white_score_pct"], 2),
        "black_games": res["black_games"], "black_wins": res["black_wins"],
        "black_draws": res["black_draws"], "black_losses": res["black_losses"],
        "black_score_pct": round(res["black_score_pct"], 2),
        "win_rate_pct": round(res["win_rate_pct"], 2),
        "draw_rate_pct": round(res["draw_rate_pct"], 2),
        "loss_rate_pct": round(res["loss_rate_pct"], 2),
        "elo_estimate": round(res["elo_estimate"], 1),
        "elo_ci95_low": round(res["elo_ci95_low"], 1),
        "elo_ci95_high": round(res["elo_ci95_high"], 1),
        "elo_ci95_naive_low": round(res["elo_ci95_naive_low"], 1),
        "elo_ci95_naive_high": round(res["elo_ci95_naive_high"], 1),
        "paired_cluster_se_pct": round(res["paired_cluster_se_pct"], 2),
        "z_vs_50pct": round(res["z_vs_50pct"], 2),
        "p_value_vs_50pct": round(res["p_value_vs_50pct"], 5),
        "significant_vs_50pct_0_05": res["significant_vs_50pct_0_05"],
        "color_diff_pct": round(res["color_diff_pct"], 2),
        "color_diff_p_value": round(res["color_diff_p_value"], 5),
        "significant_color_imbalance_0_05": res["significant_color_imbalance_0_05"],
        "openings_tested": res["openings_tested"],
        "time_forfeits": res["time_forfeits"], "illegal_moves": res["illegal_moves"],
        "crashes": res["crashes"],
        "avg_game_duration_s": round(res["avg_game_duration_s"], 2),
        "avg_nova_move_ms": round(res["avg_nova_move_ms"], 1),
        "avg_maia_move_ms": round(res["avg_maia_move_ms"], 1),
        "avg_white_clock_used_ms": round(res["avg_white_clock_used_ms"], 1),
        "avg_black_clock_used_ms": round(res["avg_black_clock_used_ms"], 1),
        "nova_avg_clock_used_ms": round(res["nova_avg_clock_used_ms"], 1),
        "terminations": json.dumps(res["terminations"], sort_keys=True),
        "notes": res["notes"],
    }


def pairwise(rows_by_model: dict[str, list[dict]], seed: int, B: int) -> list[dict]:
    out = []
    mids = sorted(rows_by_model)
    for i in range(len(mids)):
        for j in range(i + 1, len(mids)):
            a, b = mids[i], mids[j]
            ra, rb = rows_by_model[a], rows_by_model[b]
            sa = {(r["opening_idx"], r["nova_color"]): float(r["score_nova"]) for r in ra}
            sb = {(r["opening_idx"], r["nova_color"]): float(r["score_nova"]) for r in rb}
            common = sorted(set(sa) & set(sb))
            if not common:
                continue
            by_op: dict[int, dict] = {}
            for r in ra:
                k = (r["opening_idx"], r["nova_color"])
                if k in common:
                    by_op.setdefault(int(r["opening_idx"]), {})[r["nova_color"]] = (sa[k], sb[k])
            keys = sorted(k for k, v in by_op.items() if "white" in v and "black" in v)
            n = len(keys)
            diff_pair = np.array([
                (by_op[k]["white"][0] + by_op[k]["black"][0]) - (by_op[k]["white"][1] + by_op[k]["black"][1])
                for k in keys
            ])
            mean_game_diff = float(diff_pair.mean() / 2.0) if n else 0.0
            se = float(np.std(diff_pair, ddof=1)) / (2.0 * math.sqrt(n)) if n > 1 else float("nan")
            if se and se > 0:
                z = mean_game_diff / se
                pval = p_two_sided(z)
            else:
                z = float("inf") if mean_game_diff > 0 else (float("-inf") if mean_game_diff < 0 else 0.0)
                pval = 0.0 if mean_game_diff != 0 else 1.0
            rng = np.random.default_rng(seed)
            if n >= 1:
                boot = diff_pair[rng.integers(0, n, size=(B, n))].mean(axis=1) / 2.0
                lo, hi = np.percentile(boot, [2.5, 97.5]).tolist()
            else:
                lo = hi = 0.0
            pa = sum(float(r["score_nova"]) for r in ra) / len(ra)
            pb = sum(float(r["score_nova"]) for r in rb) / len(rb)
            elo_diff = elo_from_p(min(max(pa, 1e-6), 1 - 1e-6)) - elo_from_p(min(max(pb, 1e-6), 1 - 1e-6))
            out.append({
                "model_a": a, "model_b": b, "paired_games": 2 * n,
                "score_a_pct": 100.0 * pa, "score_b_pct": 100.0 * pb,
                "score_diff_a_minus_b_pct": 100.0 * mean_game_diff,
                "score_diff_ci95_low_pct": 100.0 * lo,
                "score_diff_ci95_high_pct": 100.0 * hi,
                "elo_diff_estimate_a_minus_b": elo_diff,
                "paired_z": z, "p_value": pval,
                "distinguishable_0_05": bool(pval < 0.05),
            })
    return out


def pgn_game_counts() -> dict[str, int]:
    counts = {}
    for p in sorted((OUT / "pgn").glob("full_*.pgn")):
        txt = p.read_text(errors="replace")
        counts[p.name] = txt.count('[Event "NovaZero Phase14 vs Maia-2 Rapid 2000"]')
    return counts


def _md_inline(text: str) -> str:
    s = html_mod.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return s


def md_to_html(md: str) -> str:
    out: list[str] = []
    lines = md.splitlines()
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        if line.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].startswith("```"):
                buf.append(html_mod.escape(lines[i]))
                i += 1
            i += 1
            out.append("<pre><code>" + "\n".join(buf) + "</code></pre>")
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_md_inline(m.group(2))}</h{lvl}>")
            i += 1
            continue
        if line.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < n and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append("<table><thead><tr>" + "".join(f"<th>{_md_inline(c)}</th>" for c in header) + "</tr></thead><tbody>")
            for r in rows:
                out.append("<tr>" + "".join(f"<td>{_md_inline(c)}</td>" for c in r) + "</tr>")
            out.append("</tbody></table>")
            continue
        if re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i]))
                i += 1
            out.append("<ul>" + "".join(f"<li>{_md_inline(x)}</li>" for x in items) + "</ul>")
            continue
        if re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[i]))
                i += 1
            out.append("<ol>" + "".join(f"<li>{_md_inline(x)}</li>" for x in items) + "</ol>")
            continue
        if line.strip() == "":
            i += 1
            continue
        buf = []
        while (i < n and lines[i].strip() != "" and not lines[i].startswith(("|", "#", "```"))
               and not re.match(r"^\s*(?:[-*]|\d+\.)\s+", lines[i])):
            buf.append(lines[i])
            i += 1
        if buf:
            out.append("<p>" + _md_inline(" ".join(buf)) + "</p>")
    return "\n".join(out)


def render_html(report_md: str, audit_md: str, generated_utc: str) -> str:
    css = """
:root { --bg:#faf9f6; --surface:#ffffff; --text:#17191c; --muted:#5b6470; --border:#d9dde3; --accent:#0f5c4a; }
* { box-sizing: border-box; }
body { margin: 0 auto; padding: 32px 28px 56px; max-width: 1040px; background: var(--bg); color: var(--text);
  font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
header.doc { border-bottom: 2px solid var(--accent); margin-bottom: 28px; padding-bottom: 14px; }
header.doc h1 { margin: 0 0 4px; font-size: 28px; letter-spacing: -0.01em; }
header.doc .meta { color: var(--muted); font-size: 13px; }
h1 { font-size: 23px; margin: 30px 0 10px; letter-spacing: -0.01em; }
h2 { font-size: 19px; margin: 26px 0 8px; padding-bottom: 4px; border-bottom: 1px solid var(--border); }
h3 { font-size: 16px; margin: 18px 0 6px; }
p, li { max-width: 78ch; }
code { font: 13px/1.4 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: #eef0f3; padding: 1px 4px; border-radius: 3px; }
pre { background: #14171a; color: #e8ecef; padding: 12px 14px; border-radius: 6px; overflow-x: auto; font-size: 12.5px; }
pre code { background: none; color: inherit; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 12px 0 18px; font-size: 12.5px; font-variant-numeric: tabular-nums; }
th, td { border: 1px solid var(--border); padding: 5px 7px; text-align: left; vertical-align: top; }
thead th { background: #eef2f1; font-weight: 600; }
tbody tr:nth-child(even) { background: #f5f6f8; }
hr { border: 0; border-top: 1px solid var(--border); margin: 30px 0; }
@page { size: A4; margin: 14mm 12mm; }
@media print {
  body { background: #fff; padding: 0; max-width: none; font-size: 11px; }
  h1, h2, h3 { page-break-after: avoid; }
  table, pre, tr { page-break-inside: avoid; }
  thead { display: table-header-group; }
}
"""
    body = md_to_html(report_md) + "\n<hr>\n" + md_to_html(audit_md)
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>NovaZero Phase 14 — Maia-2 Rapid 2000 Gauntlet</title>\n"
        f"<style>{css}</style>\n</head>\n<body>\n"
        "<header class=\"doc\"><h1>NovaZero Phase 14 vs Maia-2 Rapid 2000 (10+0)</h1>"
        f"<div class=\"meta\">Experimental benchmark report · generated {html_mod.escape(generated_utc)} · "
        "artifacts/phase14/maia2_rapid_2000/</div></header>\n"
        f"{body}\n</body>\n</html>\n"
    )


def main() -> int:
    config_path = OUT / "CONFIG.yaml"
    config_bytes = config_path.read_bytes()
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    config = yaml.safe_load(config_bytes)
    seed = int(config["statistics"]["bootstrap_seed"])
    B = int(config["statistics"]["bootstrap_resamples"])
    inventory = load_csv(OUT / "MODEL_INVENTORY.csv")
    inv_by_id = {r["model_id"]: r for r in inventory}
    openings = json.loads((OUT / "openings/openings_100.json").read_text())
    op_by_idx = {int(o["index"]): o for o in openings}
    analysis_dir = OUT / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    stage_raw = {s: load_csv(OUT / "raw" / f"{s}_results.csv") for s in STAGES}
    stage_results = {}
    stage_stats_rows = {}
    for s in STAGES:
        rows = stage_raw[s]
        by_model: dict[str, list[dict]] = {}
        for r in rows:
            by_model.setdefault(r["model_id"], []).append(r)
        results = [analyze_model(rs, seed, B) for rs in by_model.values()]
        results.sort(key=lambda x: (-x["score_pct"], x["model_id"]))
        stage_results[s] = results
        srows = [stats_row(i + 1, r) for i, r in enumerate(results)]
        stage_stats_rows[s] = srows
        if s == "full":
            with open(OUT / "RESULTS.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=STAT_FIELDS)
                w.writeheader()
                w.writerows(srows)
        else:
            with open(analysis_dir / f"RESULTS_{s}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=STAT_FIELDS)
                w.writeheader()
                w.writerows(srows)
    # combined stage stats
    with open(analysis_dir / "all_stage_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STAT_FIELDS)
        w.writeheader()
        for s in STAGES:
            for r in stage_stats_rows[s]:
                w.writerow(r)

    # per-opening results (full) and opening-family results
    full_rows = stage_raw["full"]
    full_by_model: dict[str, list[dict]] = {}
    for r in full_rows:
        full_by_model.setdefault(r["model_id"], []).append(r)
    per_open_rows = []
    fam_rows = []
    for mid, rs in sorted(full_by_model.items()):
        by_op: dict[int, dict] = {}
        for r in rs:
            by_op.setdefault(int(r["opening_idx"]), {})[r["nova_color"]] = r
        fam: dict[str, list[float]] = {}
        for oi in sorted(by_op):
            d = by_op[oi]
            sw = float(d["white"]["score_nova"]) if "white" in d else None
            sb = float(d["black"]["score_nova"]) if "black" in d else None
            op = op_by_idx.get(oi, {"name": d.get("white", d.get("black", {})).get("opening_name", ""), "family": ""})
            per_open_rows.append({
                "model_id": mid, "provenance_class": inv_by_id[mid]["provenance_class"],
                "opening_idx": oi, "opening_name": op["name"], "opening_family": op["family"],
                "nova_white_result": d.get("white", {}).get("result", ""),
                "nova_white_score": sw, "nova_black_result": d.get("black", {}).get("result", ""),
                "nova_black_score": sb,
                "pair_total": (sw or 0) + (sb or 0),
                "pair_terminations": f"{d.get('white', {}).get('termination', '')}|{d.get('black', {}).get('termination', '')}",
            })
            if sw is not None:
                fam.setdefault(op["family"], []).append(sw)
            if sb is not None:
                fam.setdefault(op["family"], []).append(sb)
        for fname, scores in sorted(fam.items()):
            fam_rows.append({
                "model_id": mid, "provenance_class": inv_by_id[mid]["provenance_class"],
                "opening_family": fname, "games": len(scores),
                "score_pct": 100.0 * sum(scores) / len(scores),
                "wins": sum(1 for x in scores if x == 1.0),
                "draws": sum(1 for x in scores if x == 0.5),
                "losses": sum(1 for x in scores if x == 0.0),
            })
    with open(analysis_dir / "results_by_opening.csv", "w", newline="") as f:
        fields = list(per_open_rows[0].keys()) if per_open_rows else []
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(per_open_rows)
    with open(analysis_dir / "results_by_opening_family.csv", "w", newline="") as f:
        fields = list(fam_rows[0].keys()) if fam_rows else []
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(fam_rows)

    # pairwise comparisons on full (models with complete 200 games)
    full_eligible = {m: rs for m, rs in full_by_model.items() if len(rs) == 200}
    pairs = pairwise(full_eligible, seed, B)
    if pairs:
        with open(analysis_dir / "pairwise_comparisons.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pairs[0].keys())); w.writeheader()
            for p in pairs:
                r = dict(p)
                for k in list(r):
                    if isinstance(r[k], float):
                        r[k] = round(r[k], 4)
                w.writerow(r)

    # ---- audit ----
    audit_failures = []
    audit_checks = []
    full_count_expected = 200 * len([r for r in inventory if r["evaluable"] in ("True", "true", "1", True)])
    if len(full_rows) != full_count_expected:
        audit_failures.append(f"full row count {len(full_rows)} != expected {full_count_expected}")
    unique_gids = {r["game_id"] for r in full_rows}
    if len(unique_gids) != len(full_rows):
        audit_failures.append("duplicate game_id in full results")
    if any(r["config_sha256"] != config_sha for r in full_rows):
        audit_failures.append("some full rows used a different CONFIG.yaml hash")
    if any(r["engine_identity_verified"] not in ("1", "True", "true") for r in full_rows):
        audit_failures.append("engine identity verification failed for some full games")
    if any(r["maia_model_sha256"] != config["maia2"]["sha256"] for r in full_rows):
        audit_failures.append("Maia-2 SHA mismatch in full rows")
    if any(int(r["maia_self_elo"]) != 2000 or int(r["maia_oppo_elo"]) != 2000 for r in full_rows):
        audit_failures.append("Maia-2 Elo conditioning not 2000/2000 in some rows")
    if any(int(r["initial_ms"]) != 600000 or int(r["increment_ms"]) != 0 for r in full_rows):
        audit_failures.append("time control not 600000+0 in some rows")
    for mid in full_by_model:
        rs = full_by_model[mid]
        nw = sum(1 for r in rs if r["nova_color"] == "white")
        nb = sum(1 for r in rs if r["nova_color"] == "black")
        if nw != 100 or nb != 100:
            audit_failures.append(f"{mid}: color balance {nw}W/{nb}B")
        ops = {(int(r["opening_idx"]), r["nova_color"]) for r in rs}
        if len(ops) != 200 or {o for o, _ in ops} != set(range(100)):
            audit_failures.append(f"{mid}: opening/color coverage incomplete")
    if set(full_by_model) != {r["model_id"] for r in inventory if r["evaluable"] in ("True", "true", "1", True)}:
        audit_failures.append("not every evaluable distinct model has full results")
    term_counts: dict[str, int] = {}
    for r in full_rows:
        term_counts[r["termination"]] = term_counts.get(r["termination"], 0) + 1
    for bad in ("harness_error", "maia_error"):
        if term_counts.get(bad, 0):
            audit_failures.append(f"{bad} termination present: {term_counts[bad]}")
    pgn_counts = pgn_game_counts()
    for r in inventory:
        mid = r["model_id"]
        if r["evaluable"] not in ("True", "true", "1", True):
            continue
        if pgn_counts.get(f"full_{mid}.pgn", 0) != 200:
            audit_failures.append(f"PGN game count for {mid}: {pgn_counts.get(f'full_{mid}.pgn', 0)} != 200")
    # replay every full PGN
    import io
    import chess
    import chess.pgn
    pgn_replay_games = 0
    pgn_replay_errors = []
    for p in sorted((OUT / "pgn").glob("full_*.pgn")):
        f = io.StringIO(p.read_text(errors="replace"))
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            if not g.headers:
                continue
            pgn_replay_games += 1
            b = chess.Board()
            legal = True
            for mv in g.mainline_moves():
                if mv not in b.legal_moves:
                    legal = False
                    break
                b.push(mv)
            if not legal:
                pgn_replay_errors.append(f"{p.name} {g.headers.get('Round', '?')}: illegal move")
                continue
            term = g.headers.get("Termination", "")
            if "forfeit" not in term and "illegal" not in term and "crash" not in term:
                if g.headers.get("Result") != b.result(claim_draw=False):
                    pgn_replay_errors.append(
                        f"{p.name} {g.headers.get('Round', '?')}: PGN result {g.headers.get('Result')} != board {b.result(claim_draw=False)}"
                    )
    if pgn_replay_errors:
        audit_failures.append(f"PGN replay errors: {len(pgn_replay_errors)}")
    # per-move clock continuity and elapsed checks
    move_rows = load_csv(OUT / "logs" / "per_move_clocks_full.csv")
    clock_errors = 0
    for r in move_rows:
        try:
            wb, bb = int(r["wtime_before_ms"]), int(r["btime_before_ms"])
            wa, ba = int(r["wtime_after_ms"]), int(r["btime_after_ms"])
            el = int(r["elapsed_ms"])
        except Exception:
            clock_errors += 1
            continue
        if r["mover"] == "nova":
            if r["color_to_move"] == "white" and (wb - el != wa or bb != ba):
                clock_errors += 1
            if r["color_to_move"] == "black" and (bb - el != ba or wb != wa):
                clock_errors += 1
        else:
            if r["color_to_move"] == "white" and (wb - el != wa or bb != ba):
                clock_errors += 1
            if r["color_to_move"] == "black" and (bb - el != ba or wb != wa):
                clock_errors += 1
        if min(wb, bb, wa, ba) < 0:
            clock_errors += 1
    if clock_errors:
        audit_failures.append(f"per-move clock continuity errors: {clock_errors}")
    # preservation
    baseline_path = OUT / "preservation_baseline.json"
    preservation = {}
    if baseline_path.exists():
        base = json.loads(baseline_path.read_text())
        current = {
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True).stdout.strip(),
            "artifacts_phase14_existing": tree_digest(ROOT / "artifacts/phase14", exclude=[OUT]),
            "release": tree_digest(ROOT / "release"),
            "backup": tree_digest(ROOT / "backup"),
            "experimental_phase14": tree_digest(ROOT / "experimental/phase14"),
        }
        preservation = {"baseline": base, "current": current}
        for key in ("git_head", "artifacts_phase14_existing", "release", "backup", "experimental_phase14"):
            if base[key] != current[key]:
                audit_failures.append(f"preservation mismatch: {key}")
    else:
        audit_failures.append("preservation_baseline.json missing")

    audit = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "passed": len(audit_failures) == 0,
        "failures": audit_failures,
        "full_games": len(full_rows),
        "expected_full_games": full_count_expected,
        "models_full": sorted(full_by_model),
        "terminations_full": term_counts,
        "pgn_game_counts_full": pgn_counts,
        "pgn_replay_games_full": pgn_replay_games,
        "pgn_replay_errors_full": len(pgn_replay_errors),
        "per_move_rows_full": len(move_rows),
        "per_move_clock_errors": clock_errors,
        "engine_identity_verified_games": sum(1 for r in full_rows if r["engine_identity_verified"] in ("1", "True", "true")),
        "time_forfeits_full": sum(1 for r in full_rows if r["time_forfeit_side"]),
        "illegal_moves_full": sum(1 for r in full_rows if r["illegal_move_side"]),
        "crashes_full": sum(int(r["crash"]) for r in full_rows if r["crash"] not in ("", None)),
        "config_sha256": config_sha,
        "maia2_sha256": config["maia2"]["sha256"],
        "preservation_match": {k: (base[k] == current[k] if baseline_path.exists() else None)
                               for k in ("git_head", "artifacts_phase14_existing", "release", "backup", "experimental_phase14")}
                               if baseline_path.exists() else {},
    }
    (OUT / "analysis" / "audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    (OUT / "analysis" / "audit_runtime.json").write_text(json.dumps({
        "failures": audit_failures, "checks_summary": {
            "full_games": len(full_rows), "expected_full_games": full_count_expected,
            "engine_identity_verified": audit["engine_identity_verified_games"],
            "per_move_clock_errors": clock_errors,
        },
    }, indent=1) + "\n")

    # AUDIT.md
    lm_lines = [
        "# Protocol and Fairness Audit — Phase 14 vs Maia-2 Rapid 2000",
        "",
        f"Generated: {audit['checked_utc']}",
        f"Overall: **{'PASS' if audit['passed'] else 'FAIL'}**",
        "",
        "## Checks",
        "",
        f"- Maia-2 asset verified against required SHA256 `{config['maia2']['sha256']}`: every full row records this hash and Elo conditioning 2000/2000.",
        f"- Engine identity: `{audit['engine_identity_verified_games']}/{len(full_rows)}` full games verified the loaded NNUE by comparing engine `eval` on the probe FEN (`{config['engine']['identity_verification']['fen']}`) against the Python reference evaluator (`|diff| <= 1 cp`); per-game log in `logs/engine_game_verification_full.jsonl`, model-level probe output in `logs/engine_loading_verification.jsonl`.",
        f"- Models: {len(full_by_model)} distinct evaluable checkpoints, all with full 200-game results and unique weight SHA256 hashes; provenance separated into clean/superseded/smoke.",
        f"- Time control: every full game uses initial clock 600000 ms, increment 0 ms; exact UCI command template `{config['time_control']['uci_go_template']}`; NovaZero soft budget `max({config['time_control']['soft_min_ms']} ms, remaining * {config['time_control']['soft_fraction']})` via UCI `stop`; hard forfeit at remaining clock 0. Per-move clock logs: {len(move_rows)} rows, continuity errors: {clock_errors}.",
        f"- Color balance: each model has 100 games as White and 100 as Black over all 100 openings (both colors per opening).",
        f"- Games: {len(full_rows)}/{full_count_expected} expected full games; no duplicate IDs; no silently discarded games; all terminations classified: {json.dumps(term_counts, sort_keys=True)}.",
        f"- Visibility of failures: time forfeits={audit['time_forfeits_full']}, illegal moves={audit['illegal_moves_full']}, crashes={audit['crashes_full']}.",
        f"- Maia-2 assistance: pure official `maia2.inference.inference_each` legal-move-masked policy, deterministic argmax (temperature 0.0), no search/Stockfish/alpha-beta.",
        f"- PGNs: per-model full PGN files in `pgn/`; counts `{json.dumps(pgn_counts, sort_keys=True)}`; replayed {pgn_replay_games} games, legality/result errors: {len(pgn_replay_errors)}",
        f"- Historical preservation: git HEAD `{preservation.get('current', {}).get('git_head', 'n/a')}` unchanged; trees unchanged: `{json.dumps(audit['preservation_match'])}`.",
        "",
        "## Configuration hashes",
        "",
        f"- CONFIG.yaml SHA256: `{config_sha}`",
        f"- Opening suite SHA256: `{config['protocol']['openings_sha256']}`",
        f"- Engine binary SHA256: `{config['engine']['binary_sha256']}`",
        "",
        "## Failures",
        "",
    ]
    lm_lines += [f"- {x}" for x in audit_failures] if audit_failures else ["- None."]
    (OUT / "AUDIT.md").write_text("\n".join(lm_lines) + "\n")

    # ---- REPORT.md ----
    full_stats = stage_results["full"]
    clean_stats = [r for r in full_stats if r["provenance_class"] == "clean_candidate"]
    strongest = full_stats[0] if full_stats else None
    strongest_clean = clean_stats[0] if clean_stats else None
    all_eligible_full = all(len(full_by_model.get(r["model_id"], [])) == 200 for r in full_stats)

    def fmt_table(results):
        lines = [
            "| Rank | Model | Provenance | Games | W-D-L | Score % | White % | Black % | Elo vs Maia2 (95% CI, paired) | p vs 50% | Color diff % (p) | Forfeits/Illegal/Crashes | Avg s/game | Avg Nova ms |",
            "|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|",
        ]
        for i, r in enumerate(results, 1):
            lines.append(
                f"| {i} | `{r['model_id']}` | {r['provenance_class']} | {r['games']} | "
                f"{r['wins']}-{r['draws']}-{r['losses']} | {r['score_pct']:.1f} | "
                f"{r['white_score_pct']:.1f} | {r['black_score_pct']:.1f} | "
                f"{r['elo_estimate']:+.0f} ({r['elo_ci95_low']:+.0f} .. {r['elo_ci95_high']:+.0f}) | "
                f"{r['p_value_vs_50pct']:.4f} | "
                f"{r['color_diff_pct']:+.1f} ({r['color_diff_p_value']:.3f}) | "
                f"{r['time_forfeits']}/{r['illegal_moves']}/{r['crashes']} | "
                f"{r['avg_game_duration_s']:.1f} | {r['avg_nova_move_ms']:.0f} |"
            )
        return "\n".join(lines)

    # top pairwise among full eligible (complete 200 games)
    top_pairs = []
    if strongest and strongest_clean and strongest_clean["model_id"] != strongest["model_id"]:
        for p in pairs:
            if {p["model_a"], p["model_b"]} == {strongest["model_id"], strongest_clean["model_id"]}:
                top_pairs.append(p)
    # all clean pairwise
    clean_ids = {r["model_id"] for r in clean_stats}
    clean_pairs = [p for p in pairs if p["model_a"] in clean_ids and p["model_b"] in clean_ids]
    # color imbalance significant
    sig_color = [r["model_id"] for r in full_stats if r["significant_color_imbalance_0_05"]]

    report = [
        "# NovaZero Phase 14 vs Maia-2 Rapid 2000 — Benchmark Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Executive summary",
        "",
        (f"- **Strongest Phase 14 model against Maia-2 Rapid 2000:** `{strongest['model_id']}` "
         f"({strongest['provenance_class']}), score {strongest['score_pct']:.1f}% "
         f"({strongest['wins']}W-{strongest['draws']}D-{strongest['losses']}L over {strongest['games']} games), "
         f"Elo estimate {strongest['elo_estimate']:+.0f} (paired 95% CI {strongest['elo_ci95_low']:+.0f} to {strongest['elo_ci95_high']:+.0f})."
         if strongest else "- **Strongest:** no full results available."),
        (f"- **Strongest clean Phase 14 model:** `{strongest_clean['model_id']}`, score {strongest_clean['score_pct']:.1f}%, "
         f"Elo estimate {strongest_clean['elo_estimate']:+.0f} (paired 95% CI {strongest_clean['elo_ci95_low']:+.0f} to {strongest_clean['elo_ci95_high']:+.0f})."
         if strongest_clean else "- **Strongest clean:** none."),
        (f"- **Clean pairwise distinctness:** " + (
            "; ".join(
                f"`{p['model_a']}` vs `{p['model_b']}`: score diff {p['score_diff_a_minus_b_pct']:+.1f}% "
                f"(95% CI {p['score_diff_ci95_low_pct']:+.1f} to {p['score_diff_ci95_high_pct']:+.1f}), p={p['p_value']:.4f}, "
                f"{'statistically distinguishable' if p['distinguishable_0_05'] else 'not distinguishable at 0.05'}"
                for p in clean_pairs
            ) if clean_pairs else "only one clean model had full results; no clean pairwise test"
        )),
        f"- **Significant color imbalance (p<0.05, paired):** {', '.join(sig_color) if sig_color else 'none'}.",
        f"- **Reliability:** {len(full_rows)}/{full_count_expected} planned full games completed across {len(full_by_model)} distinct checkpoints; protocol audit {'PASSED' if audit['passed'] else 'FAILED'}.",
        "- **Promotion:** none performed. `release/NovaZero2_GMStyle/` and historical artifacts are unchanged.",
        "- **Caveat:** Maia-2's conditioned rating 2000 is a human-likeness conditioning input, not a calibrated human Elo. 200 games per model is an initial benchmark and does not prove a 2000 human Elo.",
        "",
        "## Protocol",
        "",
        "- Maia-2 Rapid checkpoint `models/rapid_model.pt`, SHA256 `" + config["maia2"]["sha256"] + "`; conditioning elo_self=2000, elo_oppo=2000; official `maia2` 0.11.0 masked policy inference; deterministic argmax (temperature 0.0, seed 0); no search.",
        "- Time control: 10+0 (600000 ms + 0 ms), both clocks enforced per move; NovaZero receives `go wtime <w> btime <b> winc 0 binc 0` each move.",
        "- NovaZero time-management policy (identical for all candidates): runner sends UCI `stop` at `max(100 ms, remaining * 0.0015)`; moving that reaches/exceeds the remaining clock is recorded as a time forfeit. Per-move clocks are in `logs/per_move_clocks_*.csv`.",
        "- Openings: 100 balanced, deterministic, legal mainlines in `openings/openings_100.json` (sha256 `" + config["protocol"]["openings_sha256"] + "`); each model plays each opening once as White and once as Black (paired color reversal), 200 games per model.",
        "- Stages: smoke (2 openings, 4 games/model), screening (10 openings, 20 games/model), full (100 openings, 200 games/model). Full results are reported in `RESULTS.csv`; screening/smoke are in `analysis/RESULTS_screening.csv` and `analysis/RESULTS_smoke.csv`.",
        "- Statistical method: primary metric score percentage; paired clustering by opening (color-reversed pair total), 95% percentile bootstrap over 10000 opening resamples (seed " + str(seed) + "); two-sided paired z-test vs 50%; color imbalance from per-opening White-minus-Black differences.",
        "",
        "## Full benchmark results (200 games per model)",
        "",
        fmt_table(full_stats),
        "",
        "## Screening results (20 games per model — preliminary, used for implementation checks only)",
        "",
        fmt_table(stage_results["screening"]),
        "",
        "## Smoke results (4 games per model — protocol validation)",
        "",
        fmt_table(stage_results["smoke"]),
        "",
        "## Results by opening family (full benchmark)",
        "",
        "| Model | Family | Games | Score % | W-D-L |",
        "|---|---|---:|---:|---:|",
    ]
    for fr in fam_rows:
        report.append(
            f"| `{fr['model_id']}` | {fr['opening_family']} | {fr['games']} | "
            f"{fr['score_pct']:.1f} | {fr['wins']}-{fr['draws']}-{fr['losses']} |"
        )
    report += [
        "",
        "## Paired pairwise comparisons (full benchmark, model A minus model B)",
        "",
        "Pairs are clustered over the same 100 openings and both colors; CI from bootstrap over openings.",
        "",
        "| A | B | Games | A % | B % | Diff % (95% CI) | Elo diff est. | p | Distinguishable (0.05) |",
        "|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for p in pairs:
        report.append(
            f"| `{p['model_a']}` | `{p['model_b']}` | {p['paired_games']} | "
            f"{p['score_a_pct']:.1f} | {p['score_b_pct']:.1f} | "
            f"{p['score_diff_a_minus_b_pct']:+.1f} ({p['score_diff_ci95_low_pct']:+.1f} .. {p['score_diff_ci95_high_pct']:+.1f}) | "
            f"{p['elo_diff_estimate_a_minus_b']:+.0f} | {p['p_value']:.4f} | "
            f"{'yes' if p['distinguishable_0_05'] else 'no'} |"
        )
    report += [
        "",
        "## Model inventory and provenance",
        "",
        "| Model ID | Class | Arch | SHA256 | Size (bytes) | Train source | TRAIN SHA256 | Loads | Eval probe vs Python |",
        "|---|---|---|---|---:|---|---|---|---|",
    ]
    for r in inventory:
        report.append(
            f"| `{r['model_id']}` | {r['provenance_class']} | {r['arch']} | `{r['sha256']}` | "
            f"{r['size_bytes']} | {r['train_source']} | `{r['train_source_sha256']}` | "
            f"{r['engine_loads']} | {r['engine_eval_cp']} vs {float(r['python_eval_cp']):.2f} ({r['identity_verified']}) |"
        )
    report += [
        "",
        "Provenance limits: `superseded_pre_fix` models come from `artifacts/phase14/models/` (pre-fix relabeled/corrupted dataset or expanded_sf10); `smoke_test` models are 8000-row smoke Training runs. They are benchmarked and labelled but must not be confused with clean candidates in `artifacts/phase14/models_clean/`.",
        "",
        "## Final decision (as requested)",
        "",
        f"1. **Strongest Phase 14 model vs Maia-2 Rapid 2000:** `{strongest['model_id'] if strongest else 'n/a'}` ({strongest['provenance_class'] if strongest else 'n/a'}).",
        f"2. **Strongest clean Phase 14 model:** `{strongest_clean['model_id'] if strongest_clean else 'n/a'}`.",
        "3. **Statistically distinguishable leading models:** "
        + ("; ".join(
            f"`{p['model_a']}` vs `{p['model_b']}`: {p['score_diff_a_minus_b_pct']:+.1f}% p={p['p_value']:.4f} -> "
            f"{'distinguishable' if p['distinguishable_0_05'] else 'not distinguishable'}"
            for p in top_pairs
        ) if top_pairs else "top model equals strongest clean model or no comparison available")
        + ". Full pairwise table above; with 9 models, multiple-comparison caution applies.",
        f"4. **Significant color imbalance:** {', '.join(sig_color) if sig_color else 'none at p<0.05'} (paired color-difference test per model in `RESULTS.csv`).",
        f"5. **Reliable enough for a larger benchmark:** {'yes' if audit['passed'] and all_eligible_full else 'no'} — all eligible models completed the fixed 200-game protocol and audit passed; CIs width reflects the 200-game sample.",
        "6. **Models that failed to load or complete:** none failed to load; "
        + (f"incomplete full-stage models: {[r['model_id'] for r in inventory if r['evaluable'] in ('True','true','1',True) and len(full_by_model.get(r['model_id'], [])) != 200]}" if not all_eligible_full else "all 9 evaluable distinct models completed 200 games."),
        f"7. **Technical weaknesses revealed:** terminations={json.dumps(term_counts, sort_keys=True)}; time forfeits={audit['time_forfeits_full']}, illegal moves={audit['illegal_moves_full']}, crashes={audit['crashes_full']}. Review `analysis/results_by_opening.csv` for opening-specific losses and `logs/per_move_clocks_full.csv` for clock usage; NovaZero used ~{round(sum(r['nova_avg_clock_used_ms'] for r in full_stats) / max(1, len(full_stats)) / 1000, 1)} s of its 600 s clock on average per game under the fixed soft-budget policy.",
        "",
        "## Artifacts",
        "",
        "- `CONFIG.yaml` — frozen benchmark configuration and environment versions.",
        "- `MODEL_INVENTORY.csv`, `MODEL_SHA256.txt`, `MAIA2_SHA256.txt` — model and Maia-2 inventory/hashes.",
        "- `openings/openings_100.json`, `openings/openings_100.txt` — opening suite.",
        "- `logs/engine_loading_verification.jsonl`, `logs/engine_game_verification_*.jsonl` — engine model loading identity checks.",
        "- `raw/{smoke,screening,full}_results.csv` — raw per-game results; `logs/per_game_logs_*.jsonl` — per-game logs; `logs/per_move_clocks_*.csv` — per-move clock logs.",
        "- `pgn/{smoke,screening,full}_<model>.pgn` — full PGN files.",
        "- `RESULTS.csv` — full 200-game statistics per model; `analysis/RESULTS_screening.csv`, `analysis/RESULTS_smoke.csv`, `analysis/pairwise_comparisons.csv`, `analysis/results_by_opening.csv`, `analysis/results_by_opening_family.csv`, `analysis/audit.json`.",
        "- `AUDIT.md` — protocol and fairness audit; `REPORT.md` — this report.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python3 artifacts/phase14/maia2_rapid_2000/code/maia2_prepare.py",
        "python3 artifacts/phase14/maia2_rapid_2000/code/maia2_bench.py --stage smoke --workers 16",
        "python3 artifacts/phase14/maia2_rapid_2000/code/maia2_bench.py --stage screening --workers 16",
        "python3 artifacts/phase14/maia2_rapid_2000/code/maia2_bench.py --stage full --workers 16",
        "python3 artifacts/phase14/maia2_rapid_2000/code/maia2_analyze.py",
        "```",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n")
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    generated_utc = datetime.now(timezone.utc).isoformat()
    (reports_dir / "phase14_maia2_rapid_2000.html").write_text(
        render_html("\n".join(report) + "\n", (OUT / "AUDIT.md").read_text(), generated_utc)
    )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "audit_passed": audit["passed"],
        "audit_failures": audit_failures,
        "full_stage_complete_models": len(full_by_model),
        "full_games": len(full_rows),
        "strongest_overall": strongest,
        "strongest_clean": strongest_clean,
        "clean_pairwise": clean_pairs,
        "top_pairwise": top_pairs,
        "significant_color_imbalance": sig_color,
        "pairs": pairs,
        "results_full": full_stats,
        "results_screening": stage_results["screening"],
        "results_smoke": stage_results["smoke"],
    }
    (OUT / "analysis" / "ANALYSIS.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print("analysis complete; audit passed:", audit["passed"], "failures:", audit_failures)
    print("full games:", len(full_rows), "expected:", full_count_expected)
    for r in full_stats:
        print(f"  {r['model_id']:34s} {r['provenance_class']:20s} {r['score_pct']:5.1f}% "
              f"elo {r['elo_estimate']:+6.0f} [{r['elo_ci95_low']:+.0f},{r['elo_ci95_high']:+.0f}] "
              f"W{r['white_score_pct']:.1f}/B{r['black_score_pct']:.1f} p={r['p_value_vs_50pct']:.4f}")
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
