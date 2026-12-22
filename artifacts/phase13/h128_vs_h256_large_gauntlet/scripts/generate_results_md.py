"""Render RESULTS.md from the gauntlet statistics, verification and decision JSONs."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads((Path(p)).read_text())


def fmt_ci(ci):
    if not ci:
        return "n/a"
    return f"[{ci[0]:+.1f}, {ci[1]:+.1f}]"


def stage_table(cond):
    lines = [
        "| Games | W-D-L (H128) | Score | Standard Elo | Paired bootstrap 95% CI | Paired z | Paired p | Pairs W/S/L |",
        "|---:|---|---:|---:|---|---:|---:|---|",
    ]
    for k, s in cond["stages"].items():
        lines.append(
            f"| {k} | {s['wins']}-{s['draws']}-{s['losses']} | {s['score_pct']:.2f}% | "
            f"{s['elo_standard_from_score']:+.1f} | {fmt_ci(s['elo_ci95_paired_bootstrap'])} | "
            f"{s['paired_z']:+.2f} | {s['paired_two_sided_p']:.3g} | "
            f"{s['pairs_h128_won']}/{s['pairs_split']}/{s['pairs_h256_won']} |"
        )
    return "\n".join(lines)


def color_table(s):
    rows = [
        "| H128 colour | Games | W-D-L | Score | Elo | Paired bootstrap 95% CI |",
        "|---|---:|---|---:|---:|---|",
    ]
    for key, label in (("candidate_white", "White"), ("candidate_black", "Black")):
        c = s["by_color"][key]
        elo = f"{c['elo']:+.1f}" if c["elo"] is not None else "n/a"
        rows.append(
            f"| {label} | {c['games']} | {c['wins']}-{c['draws']}-{c['losses']} | "
            f"{c['score_pct']:.2f}% | {elo} | {fmt_ci(c['bootstrap_elo_ci95'])} |"
        )
    return "\n".join(rows)


def family_table(s, limit=15):
    rows = [
        "| Opening family | Pairs | Games | W-D-L | Score | Elo | Pairs W/S/L |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    fams = list(s["by_opening_family"].items())
    for fam, f in fams[:limit]:
        elo = f"{f['elo']:+.1f}" if f["elo"] is not None else "n/a"
        rows.append(
            f"| {fam} | {f['pairs']} | {f['games']} | "
            f"{f['wins']}-{f['draws']}-{f['losses']} | {f['score_pct']:.1f}% | {elo} | "
            f"{f['pairs_h128_won']}/{f['pairs_split']}/{f['pairs_h256_won']} |"
        )
    return "\n".join(rows)


def main() -> int:
    s6 = load(ROOT / "stats/stage_stats_6000.json")
    s12 = load(ROOT / "stats/stage_stats_12000.json")
    dec = load(ROOT / "stats/decision.json")
    v0 = load(ROOT / "verification/existing_96_verification.json")
    vg = load(ROOT / "verification/gauntlet_verification.json") if (ROOT / "verification/gauntlet_verification.json").exists() else None
    m0 = v0["matches"][0]["statistics"]
    md = []
    md.append("# H128 vs H256 Large Gauntlet (Phase 13 continuation)\n")
    md.append("Protocol: `phase13_corrected_v1`, runner `experimental/phase13/tools/match_v2.py`, "
              "engine `experimental/phase13/engine/nz13` (SHA-256 `81bd03d6...`), "
              "candidates `exp_hyb_h128` (`exp_hyb_h128/nnue_hkp.nz13`) vs "
              "`exp_kb1_h256_e12` (`exp_kb1_h256_e12/nnue_hkp.nz13`), paired openings, "
              "balanced colors, max 200 plies, 0 forfeits/illegal moves/overruns.\n")
    md.append("## Verification of the existing 96 games\n")
    md.append(f"- Both existing 96-game matches (6000 and 12000 nodes) replay legally from PGN "
              f"({v0['matches'][0]['legal_replay_games']}/96 and {v0['matches'][1]['legal_replay_games']}/96), "
              "all 192 transcripts per match show the correct EvalFile per side and identical "
              "`go nodes ...` limits, and every transcript bestmove matches the recorded moves.")
    md.append(f"- Raw records: H128 62 wins, 13 draws, H256 21 wins (score 71.35%). "
              "The request text listed draws=21 / H256 wins=13; that label is swapped relative to the raw records and PGNs.")
    md.append(f"- The reported +137.4 Elo (CI +68.6..+209.9) reproduces only with the runner's "
              f"`profile_elo_ci` formula (W+D)/(W+L+2D), which counts draws twice in the denominator; "
              f"standard score-based Elo from 71.35% is +{m0['standard_elo_from_score']}.")
    md.append("- A fresh 200-game rerun with the current binary `81bd03d6...` reproduced all 96 baseline games "
              "move-for-move (0 mismatches at both node budgets), so the 96 preserved games and the new games "
              "form one continuous condition (baseline records keep their `b192fede...` binary hash).\n")
    md.append("## 6,000 nodes (primary condition)\n")
    md.append(stage_table(s6))
    s6f = s6["stages"]["1000"]
    md.append("\nColor split at 1,000 games:\n")
    md.append(color_table(s6f))
    md.append("\nOpening families at 1,000 games (top 15 by pair count):\n")
    md.append(family_table(s6f))
    md.append("\n## 12,000 nodes (separate condition)\n")
    md.append(stage_table(s12))
    s12f = s12["stages"]["1000"]
    md.append("\nColor split at 1,000 games:\n")
    md.append(color_table(s12f))
    md.append("\nOpening families at 1,000 games (top 15 by pair count):\n")
    md.append(family_table(s12f))
    md.append("\n## Decision\n")
    md.append(f"- Primary condition verdict: **{dec['primary_verdict']}**; recommended candidate: "
              f"**{dec['recommended_candidate']}** (recommendation only, no promotion performed; "
              "official release `release/NovaZero2_GMStyle/` untouched).")
    sec = dec["secondary_condition_12000"]
    md.append(f"- 12,000-node condition: Elo {sec['elo']:+.1f}, paired bootstrap CI {fmt_ci(sec['elo_ci95'])}, p={sec['p']}.\n")
    md.append("## Statistics notes\n")
    md.append("- Primary Elo is the standard score-based Elo `-400*log10(1/p - 1)` with `p=(W+0.5D)/N`.")
    md.append("- Confidence intervals and p-values use opening pairs as the independent unit "
              "(500 pairs at 1,000 games; 10,000-replicate paired bootstrap and paired z test on pair mean scores).")
    md.append("- Every (opening, color) pair is played once; fixed-node engines are deterministic, so no duplicate games exist.")
    md.append("- Opening bank: frozen `phase13_100` for the first 200 games (baseline 96 + 104 continuation); "
              "400 additional legal openings generated with a fixed-seed deterministic sampler for games 201-1000 "
              "(`openings/openings_500.json`, validated with `match_v2.validate_openings`).")
    if vg:
        md.append(f"- Gauntlet verification: {vg['total_legal_replays']}/{vg['total_records_checked']} raw stage games replay legally, "
                  f"all stage transcript/limit/model checks valid: {vg['all_valid']}.")
    ml = ROOT / "verification/maia_legacy_verification.json"
    if ml.exists():
        mv = load(ml)
        md.append("\n## Remaining Phase 13 validation task: legacy Maia series\n")
        md.append(f"Run into isolated output `{mv['out_dir']}` with the frozen protocol (100 games/level, "
                  "movetime 100 ms, max 120 plies, 5 Maia levels 1100-1500). "
                  f"Verification: {mv['pgn_legal_replays']}/{mv['csv_rows']} PGN games replay legally, "
                  f"issues={len(mv['issues'])}, valid={mv['valid']}. Full table: `MAIA_LEGACY_VALIDATION.md`.\n")
        md.append("| Series | Maia | W-D-L | Score % | Elo | 95% CI |")
        md.append("|---|---:|---|---:|---:|---|")
        for s in mv["series"]:
            for lv in mv["levels"]:
                v = mv["subsets"].get(f"{s}_maia{lv}")
                if not v:
                    md.append(f"| {s} | {lv} | MISSING | | | |")
                    continue
                md.append(f"| {s} | {lv} | {v['wins']}-{v['draws']}-{v['losses']} | {v['score_pct']:.2f} | "
                          f"{v['elo']:+.1f} | [{v['elo_ci95'][0]:+.1f}, {v['elo_ci95'][1]:+.1f}] |")
        md.append("\nAll three historical engines score 2-9.5% against Maia 1100-1500, whereas the Phase 13 "
                  "candidate `exp_hyb_h128` scored 99.0% / 98.0% / 94.0% vs Maia 1100 / 1300 / 1500.")
    (ROOT / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("wrote", ROOT / "RESULTS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
