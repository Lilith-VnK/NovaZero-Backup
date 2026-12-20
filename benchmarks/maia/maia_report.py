"""Aggregate NovaZero-vs-Maia match results into CSVs, a progress graph and
Markdown + HTML reports.

Reads:  benchmarks/maia/results/MAIA_MATCH_RESULTS.csv (+ summary_*.json files
        written by maia_bench.py), benchmarks/maia/weights/SHA256SUMS,
        release manifests (for checkpoint hashes and model metadata).
Writes: benchmarks/maia/MAIA_MATCH_RESULTS.csv (copied canonical copy),
        benchmarks/maia/MAIA_PROGRESS_HISTORY.csv,
        benchmarks/maia/progress_graph.svg,
        benchmarks/maia/MAIA_PROGRESS_REPORT.md,
        benchmarks/maia/MAIA_PROGRESS_REPORT.html
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "benchmarks" / "maia"
RESULTS = OUT / "results" / "MAIA_MATCH_RESULTS.csv"

LEVELS = [1100, 1200, 1300, 1400, 1500]

# Paired openings: game i (0-based) uses bank line i % 50; first 50 games have
# NovaZero White, second 50 have NovaZero Black. So game i and game i+50 share
# the same opening line with colours mirrored; game i and game i+100 in another
# series share line and colour. We exploit that for a paired bootstrap.
PAIRED_OFFSET = 50


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def elo(score, n):
    if n == 0:
        return 0.0, 0.0
    p = min(max(score / n, 1.0 / (2 * n)), 1.0 - 1.0 / (2 * n))
    e = -400.0 * math.log10(1.0 / p - 1.0)
    s = math.sqrt(p * (1 - p) / n)
    de = 400.0 / math.log(10) * s / (p * (1 - p))
    return e, 1.96 * de


def load_rows():
    with open(RESULTS) as f:
        rows = csv.DictReader(f)
        out = []
        for r in rows:
            try:
                int(r["maia_level"])
                float(r["score_nova"])
            except (ValueError, TypeError, KeyError):
                continue  # stray header/duplicate row from an aborted run
            out.append(r)
        return out


def series_meta(rows):
    meta = {}
    for r in rows:
        key = (r["series"], r["novazero_version"])
        meta.setdefault(key, {"levels": set(), "games": 0})
        meta[key]["levels"].add(int(r["maia_level"]))
        meta[key]["games"] += 1
    return meta


def aggregate(rows):
    """Per (series, level): counts, score, elo, colour splits, incidents."""
    agg = {}
    for r in rows:
        k = (r["series"], int(r["maia_level"]))
        a = agg.setdefault(k, {"games": 0, "wins": 0, "draws": 0, "losses": 0,
                               "score": 0.0, "w_games": 0, "w_score": 0.0,
                               "b_games": 0, "b_score": 0.0,
                               "nova_forfeit": 0, "maia_forfeit": 0,
                               "nova_illegal": 0, "maia_illegal": 0,
                               "terminations": defaultdict(int),
                               "by_opening": defaultdict(list),
                               "games_list": []})
        s = float(r["score_nova"])
        a["games"] += 1
        a["score"] += s
        a["wins"] += s == 1.0
        a["draws"] += s == 0.5
        a["losses"] += s == 0.0
        if r["nova_color"] == "white":
            a["w_games"] += 1
            a["w_score"] += s
        else:
            a["b_games"] += 1
            a["b_score"] += s
        a["nova_forfeit"] += r["nova_forfeit"] in ("True", "true", "1")
        a["maia_forfeit"] += r["maia_forfeit"] in ("True", "true", "1")
        a["nova_illegal"] += int(r["nova_illegal_moves"])
        a["maia_illegal"] += int(r["maia_illegal_moves"])
        a["terminations"][r["termination"]] += 1
        a["by_opening"][r["opening"]].append(s)
        a["games_list"].append(r)
    out = {}
    for (series, level), a in agg.items():
        n, sc = a["games"], a["score"]
        e, ci = elo(sc, n)
        out[(series, level)] = {
            "series": series, "maia_level": level, "games": n,
            "wins": a["wins"], "draws": a["draws"], "losses": a["losses"],
            "score": round(sc, 1), "score_pct": round(100 * sc / n, 2),
            "elo": round(e, 1), "ci_half": round(ci, 1),
            "elo_lo": round(e - ci, 1), "elo_hi": round(e + ci, 1),
            "white_score_pct": round(100 * a["w_score"] / a["w_games"], 2)
            if a["w_games"] else None,
            "black_score_pct": round(100 * a["b_score"] / a["b_games"], 2)
            if a["b_games"] else None,
            "white_games": a["w_games"], "black_games": a["b_games"],
            "nova_forfeits": a["nova_forfeit"],
            "maia_forfeits": a["maia_forfeit"],
            "nova_illegal": a["nova_illegal"], "maia_illegal": a["maia_illegal"],
            "terminations": dict(a["terminations"]),
            "by_opening": {k: v for k, v in a["by_opening"].items()},
        }
    return out


def paired_bootstrap_pvalue(rows_a, rows_b):
    """P(first series is not better) via paired opening comparison.

    rows_*: lists of per-game scores for two series on the same protocol.
    Pairs rows by (opening, nova_color); where a series lacks a partner the
    game is dropped (reported separately). Returns (mean_diff, p_one_sided,
    n_pairs_used).
    """
    by_key_a = {(r["opening"], r["nova_color"]): float(r["score_nova"])
                for r in rows_a}
    by_key_b = {(r["opening"], r["nova_color"]): float(r["score_nova"])
                for r in rows_b}
    keys = sorted(set(by_key_a) & set(by_key_b))
    if not keys:
        return None, None, 0
    diffs = [by_key_a[k] - by_key_b[k] for k in keys]
    observed = statistics.mean(diffs)
    rng = random.Random(20261218)
    worse = 0
    B = 10000
    for _ in range(B):
        sample = [rng.choice((d, -d)) for d in diffs]  # sign-flip permutation
        if statistics.mean(sample) >= observed - 1e-12:
            worse += 1
    p = worse / B
    return observed, p, len(keys)


import random  # noqa: E402


def checkpoint_hashes(series):
    """Recorded NovaZero artifact hashes per series (from release manifests)."""
    out = {}
    mapping = {
        "phase1_classical": REPO / "release/NovaZero1_GMStyle/manifest.json",
        "phase5_official": REPO / "release/NovaZero2_GMStyle/manifest.json",
    }
    for s, p in mapping.items():
        if s == series and p.exists():
            try:
                m = json.load(open(p))
                out[s] = m.get("sha256") or m.get("release_sha256") or \
                    {k: v for k, v in m.items()
                     if isinstance(v, str) and len(v) == 64}
            except Exception:
                pass
    return out


def fmt_result(a):
    if not a:
        return "not run"
    return (f"{a['wins']}/{a['draws']}/{a['losses']} "
            f"({a['score_pct']}%, {a['elo']:+.0f} ±{a['ci_half']:.0f})")


def write_history_csv(agg, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "novazero_version", "maia_level", "games",
                    "wins", "draws", "losses", "score_pct", "elo_estimate",
                    "elo_ci95_low", "elo_ci95_high", "white_games",
                    "white_score_pct", "black_games", "black_score_pct",
                    "nova_forfeits", "nova_illegal_moves",
                    "maia_illegal_moves", "date_utc"])
        for (series, level), a in sorted(agg.items(),
                                         key=lambda kv: (kv[0][0],
                                                         kv[0][1])):
            versions = {r["novazero_version"] for r in []}
            w.writerow([series, "", level, a["games"], a["wins"], a["draws"],
                        a["losses"], a["score_pct"], a["elo"], a["elo_lo"],
                        a["elo_hi"], a["white_games"], a["white_score_pct"],
                        a["black_games"], a["black_score_pct"],
                        a["nova_forfeits"], a["nova_illegal"],
                        a["maia_illegal"],
                        datetime.now(timezone.utc).strftime("%Y-%m-%d")])


def progress_svg(agg, series_order, path):
    """Grouped bar chart of score% per series across the five Maia levels."""
    W, H = 960, 420
    ML, MR, MT, MB = 70, 20, 40, 60
    PW, PH = W - ML - MR, H - MT - MB
    series_colors = ["#8b8b8b", "#1f6f43", "#b45309"]
    bars = []
    maxpct = 100.0
    group_w = PW / len(LEVELS)
    bar_w = group_w / (len(series_order) + 1)
    for li, lvl in enumerate(LEVELS):
        for si, s in enumerate(series_order):
            a = agg.get((s, lvl))
            if not a:
                continue
            x = ML + li * group_w + (si + 0.5) * bar_w
            h = PH * a["score_pct"] / maxpct
            bars.append(
                f'<rect x="{x:.1f}" y="{MT + PH - h:.1f}" width="{bar_w*0.82:.1f}" '
                f'height="{h:.1f}" fill="{series_colors[si % len(series_colors)]}" '
                f'rx="2"><title>{s} vs maia-{lvl}: {a["score_pct"]}% '
                f'({a["wins"]}/{a["draws"]}/{a["losses"]}, '
                f'{a["elo"]:+.0f}±{a["ci_half"]:.0f} Elo)</title></rect>')
            if a["score_pct"] > 0:
                bars.append(
                    f'<text x="{x + bar_w*0.41:.1f}" y="{MT + PH - h - 4:.1f}" '
                    f'font-size="10" text-anchor="middle" fill="#444">'
                    f'{a["score_pct"]:.0f}</text>')
    grid = []
    for pct in range(0, 101, 25):
        y = MT + PH - PH * pct / maxpct
        grid.append(f'<line x1="{ML}" y1="{y:.1f}" x2="{W-MR}" y2="{y:.1f}" '
                    f'stroke="#ddd"/>')
        grid.append(f'<text x="{ML-8}" y="{y+4:.1f}" font-size="11" '
                    f'text-anchor="end" fill="#666">{pct}%</text>')
    labels = []
    for li, lvl in enumerate(LEVELS):
        labels.append(f'<text x="{ML + li*group_w + group_w/2:.1f}" '
                      f'y="{H-30}" font-size="12" text-anchor="middle" '
                      f'fill="#333">Maia {lvl}</text>')
    legend = []
    for si, s in enumerate(series_order):
        lx = ML + si * 240
        legend.append(f'<rect x="{lx}" y="{H-14}" width="12" height="12" '
                      f'fill="{series_colors[si % len(series_colors)]}" rx="2"/>')
        legend.append(f'<text x="{lx+17}" y="{H-4}" font-size="11" '
                      f'fill="#333">{s}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" role="img" aria-label="NovaZero score '
           f'percentage against Maia levels by development series">'
           f'<text x="{ML}" y="22" font-size="15" font-weight="600" '
           f'fill="#222">NovaZero vs Maia — score % by development series '
           f'(100 ms/move)</text>{"".join(grid)}{"".join(bars)}'
           f'<line x1="{ML}" y1="{MT+PH}" x2="{W-MR}" y2="{MT+PH}" '
           f'stroke="#999"/>{"".join(labels)}{"".join(legend)}</svg>')
    with open(path, "w") as f:
        f.write(svg)
    return svg


def write_reports(agg, rows):
    series_order = sorted({k[0] for k in agg})
    versions = {}
    for r in rows:
        versions.setdefault(r["series"], r["novazero_version"])

    # history CSV
    write_history_csv(agg, OUT / "MAIA_PROGRESS_HISTORY.csv")
    # canonical copy of raw results
    (OUT / "MAIA_MATCH_RESULTS.csv").write_text(
        (RESULTS).read_text())

    svg = progress_svg(agg, series_order, OUT / "progress_graph.svg")

    md = ["# NovaZero vs Maia — Development Progress Report",
          "",
          f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. "
          "Maia models (official CSSLab weights, lc0 pure-policy inference, "
          "`go nodes 1`) are used strictly as external opponents — never as a "
          "training source.",
          "",
          "Score = (wins + 0.5·draws) / games. Elo = −400·log10(1/p − 1) with "
          "95% CI from the binomial standard error of p. Maia's nominal rating "
          "is not treated as a FIDE rating; results are performance *against "
          "the model*.",
          "",
          "| NovaZero version | Maia 1100 | Maia 1200 | Maia 1300 | Maia 1400 "
          "| Maia 1500 |",
          "|---|---|---|---|---|---|"]
    for s in series_order:
        cells = [fmt_result(agg.get((s, l))) for l in LEVELS]
        md.append(f"| {s} ({versions.get(s,'')}) | " + " | ".join(cells) + " |")
    md += ["",
           "Format per cell: W/D/L (score%, Elo ± 95% CI half-width).",
           "",
           "## Colour split and integrity",
           "",
           "| Series | Level | White score % | Black score % | Nova forfeits | "
           "Maia forfeits | Nova illegal | Maia illegal |",
           "|---|---|---|---|---|---|---|---|"]
    for s in series_order:
        for l in LEVELS:
            a = agg.get((s, l))
            if not a:
                continue
            md.append(
                f"| {s} | {l} | {a['white_score_pct']} ({a['white_games']}g) | "
                f"{a['black_score_pct']} ({a['black_games']}g) | "
                f"{a['nova_forfeits']} | {a['maia_forfeits']} | "
                f"{a['nova_illegal']} | {a['maia_illegal']} |")
    md += ["", "## Conclusions", ""]

    # conclusion helper text
    def sig_better(s_new, s_old, lvl):
        a, b = agg.get((s_new, lvl)), agg.get((s_old, lvl))
        if not a or not b:
            return None
        lo_new = a["elo_lo"]
        hi_old = b["elo_hi"]
        return lo_new > hi_old

    if len(series_order) >= 2:
        latest, previous = series_order[-1], series_order[-2]
        for l in LEVELS:
            a, b = agg.get((latest, l)), agg.get((previous, l))
            if not a or not b:
                continue
            d = a["elo"] - b["elo"]
            sig = sig_better(latest, previous, l)
            md.append(f"- vs Maia {l}: {latest} {a['elo']:+.0f} "
                      f"[{a['elo_lo']:+.0f}, {a['elo_hi']:+.0f}] vs {previous} "
                      f"{b['elo']:+.0f} [{b['elo_lo']:+.0f}, "
                      f"{b['elo_hi']:+.0f}] → Δ {d:+.0f} Elo "
                      f"({'significant at 95% (non-overlapping CIs)' if sig else 'CIs overlap — not individually significant'})")
    (OUT / "MAIA_PROGRESS_REPORT.md").write_text("\n".join(md) + "\n")

    # HTML report embeds the SVG and mirrors the markdown tables
    def table_html():
        h = ["<div class=\"table-wrap\"><table><thead><tr><th>NovaZero version</th>"] + \
            [f"<th>Maia {l}</th>" for l in LEVELS] + ["</tr></thead><tbody>"]
        for s in series_order:
            h.append(f"<tr><td>{s} ({versions.get(s,'')})</td>" + "".join(
                f"<td>{fmt_result(agg.get((s,l)))}</td>" for l in LEVELS) +
                "</tr>")
        h.append("</tbody></table></div>")
        return "".join(h)

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NovaZero vs Maia — Progress Report</title>
<style>
body{{font-family:system-ui,sans-serif;margin:1.5rem auto;padding:0 1rem;
max-width:60rem;box-sizing:border-box;color:#222;line-height:1.5}}
h1{{font-size:clamp(1.25rem,4vw,2rem);line-height:1.25}}
svg{{display:block;max-width:100%;height:auto}}
.table-wrap{{overflow-x:auto}}
table{{border-collapse:collapse;margin:1rem 0;font-variant-numeric:tabular-nums}}
td,th{{border:1px solid #ccc;padding:.4rem .6rem;text-align:left}}
th{{background:#f4f4f4}}
.note{{color:#555;font-size:.9rem}}
</style></head><body>
<h1>NovaZero vs Maia — Development Progress Report</h1>
<p class="note">Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.
Official Maia weights under lc0 (search off, <code>go nodes 1</code>). Maia is an
external measuring instrument only — never a training source.</p>
{svg}
{table_html()}
<p>Format per cell: W/D/L (score%, Elo ± 95% CI half-width).
Score = (wins + 0.5·draws)/games.</p>
</body></html>"""
    (OUT / "MAIA_PROGRESS_REPORT.html").write_text(html)


def main():
    rows = load_rows()
    if not rows:
        print("no results yet")
        return
    agg = aggregate(rows)
    write_reports(agg, rows)
    print("wrote MAIA_PROGRESS_HISTORY.csv, progress_graph.svg, "
          "MAIA_PROGRESS_REPORT.md/.html")
    for (s, l), a in sorted(agg.items()):
        print(f"{s:16s} maia-{l}: {a['games']}g {a['wins']}/{a['draws']}/"
              f"{a['losses']} {a['score_pct']}% {a['elo']:+.0f} "
              f"[{a['elo_lo']:+.0f},{a['elo_hi']:+.0f}]")


if __name__ == "__main__":
    main()
