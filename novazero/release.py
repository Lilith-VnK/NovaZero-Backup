"""Build and verify the NovaZero1_GMStyle release package.

Usage:
  python -m novazero.release --config configs/phase4_release.yaml
  python -m novazero.release --config configs/phase4_release.yaml --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_MODULES = [
    "__init__.py", "board.py", "encoding.py", "features.py", "native.py",
    "style.py", "hybrid.py", "uci.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_generated_python_cache(rel: str) -> bool:
    """Return True only for Python bytecode caches, which are runtime artifacts."""
    parts = Path(rel).parts
    return "__pycache__" in parts and rel.endswith((".pyc", ".pyo"))


def _load_json(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


def _summarize_metrics() -> dict:
    out = {}
    smoke_eval = _load_json(ROOT / "artifacts/smoke/eval.json")
    if smoke_eval:
        out["phase1_evaluator_test"] = {
            "n_test": smoke_eval.get("n_test"),
            "model": smoke_eval.get("model_metrics"),
            "baselines": smoke_eval.get("baselines"),
            "source": "artifacts/smoke/eval.json",
        }
    rl = _load_json(ROOT / "artifacts/rl_smoke/metrics.json")
    if rl:
        gate = rl.get("gate", {})
        out["phase2_rl_gate"] = {
            "gate_metric": gate.get("metric"),
            "base_val": gate.get("base_val"),
            "candidate_val": gate.get("candidate_val"),
            "promoted": gate.get("promoted"),
            "source": "artifacts/rl_smoke/metrics.json",
        }
    style = _load_json(ROOT / "artifacts/phase3/style/metrics.json")
    if style:
        out["phase3_style_test"] = {
            k: style.get(k) for k in (
                "split", "n_test", "objective_policy_top1", "style_top1",
                "style_top3", "style_ce", "objective_policy_ce",
                "type_accuracy", "type_macro_f1", "labels", "n_labels",
            ) if k in style
        }
        if "test" in style and isinstance(style["test"], dict):
            out["phase3_style_test"]["test"] = style["test"]
        out["phase3_style_test"]["source"] = "artifacts/phase3/style/metrics.json"
    ablation = _load_json(ROOT / "artifacts/phase3/ablation_phase3.json")
    if ablation:
        out["phase3_ablation"] = {
            "source": "artifacts/phase3/ablation_phase3.json",
            "relevance": ablation.get("relevance"),
            "match": ablation.get("match") or ablation.get("fixed_time_match"),
            "components": ablation.get("components") or ablation.get("rows"),
        }
    human = _load_json(ROOT / "artifacts/phase4/human_eval.json")
    if human:
        sa = human["gm_move_agreement"]["style_head"]["overall"]
        oa = human["gm_move_agreement"]["objective_policy"]["overall"]
        out["phase4_public_human_eval"] = {
            "dataset": human.get("dataset"),
            "split_id": human.get("split_id"),
            "n_positions_agreement": sa.get("n"),
            "style_head": {k: sa.get(k) for k in ("top1", "top3", "top5", "mrr", "cross_entropy", "uniform_baseline")},
            "objective_policy": {k: oa.get(k) for k in ("top1", "top3", "top5", "mrr", "cross_entropy")},
            "by_phase": {
                ph: {
                    "n": human["gm_move_agreement"]["style_head"]["by_phase"][ph].get("n"),
                    "style_top1": human["gm_move_agreement"]["style_head"]["by_phase"][ph].get("top1"),
                    "style_top3": human["gm_move_agreement"]["style_head"]["by_phase"][ph].get("top3"),
                    "objective_top1": human["gm_move_agreement"]["objective_policy"]["by_phase"][ph].get("top1"),
                } for ph in ("opening", "middlegame", "endgame")
            },
            "type_head": {
                k: human["style_consistency"]["type_head"].get(k)
                for k in ("n", "accuracy", "macro_f1")
            },
            "no_self_harm": human["no_self_harm"]["overall"],
            "hybrid_style": human["style_consistency"]["hybrid"],
            "source": "artifacts/phase4/human_eval.json",
        }
    sealed = _load_json(ROOT / "artifacts/phase4/sealed_results.json")
    if sealed:
        m = sealed["metrics"]
        out["phase4_sealed_test"] = {
            "opened_utc": sealed.get("opened_utc"),
            "sealed_sha256": sealed.get("sealed_sha256"),
            "prereg_sha256": sealed.get("prereg_sha256"),
            "passed": sealed.get("passed"),
            "checks": sealed.get("checks"),
            "style_head_overall": {
                k: m["gm_move_agreement"]["style_head"]["overall"].get(k)
                for k in ("n", "top1", "top3", "top5", "cross_entropy", "uniform_baseline")
            },
            "objective_policy_overall": {
                k: m["gm_move_agreement"]["objective_policy"]["overall"].get(k)
                for k in ("n", "top1", "top3", "top5", "cross_entropy")
            },
            "by_phase": {
                ph: {
                    "n": m["gm_move_agreement"]["style_head"]["by_phase"][ph].get("n"),
                    "style_top1": m["gm_move_agreement"]["style_head"]["by_phase"][ph].get("top1"),
                    "style_top3": m["gm_move_agreement"]["style_head"]["by_phase"][ph].get("top3"),
                    "objective_top1": m["gm_move_agreement"]["objective_policy"]["by_phase"][ph].get("top1"),
                } for ph in ("opening", "middlegame", "endgame")
            },
            "type_head": {
                k: m["style_consistency"]["type_head"].get(k)
                for k in ("n", "accuracy", "macro_f1")
            },
            "no_self_harm": m["no_self_harm"]["overall"],
            "hybrid_style": m["style_consistency"]["hybrid"],
            "source": "artifacts/phase4/sealed_results.json",
        }
    gauntlet = _load_json(ROOT / "artifacts/phase4/gauntlet.json")
    if gauntlet:
        out["phase4_external_gauntlet"] = {
            "source": "artifacts/phase4/gauntlet.json",
            "time_control": gauntlet.get("time_control"),
            "sprt": gauntlet.get("sprt"),
            "opponents": gauntlet.get("opponents"),
            "games_played": len(gauntlet.get("games", [])),
        }
    bench = _load_json(ROOT / "artifacts/benchmark_phase2.json")
    if bench:
        out["phase2_benchmark"] = {"source": "artifacts/benchmark_phase2.json", "data": bench}
    return out


def _license_audit(weights: dict) -> dict:
    return {
        "audited_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "components": [
            {
                "name": "NovaZero project code (Python + C++17 native engine)",
                "version": "Phase 4 / NovaZero1_GMStyle",
                "license": "Not declared in repository",
                "use_in_release": "Bundled in release package (novazero/, native/)",
                "status": "action_needed",
                "notes": "No LICENSE file existed in the workspace. Copyright remains with the "
                         "project authors; choose and add a license before public redistribution.",
            },
            {
                "name": "Lichess/standard-chess-games",
                "version": "2024-01 shards 0-2 (Phase 3), 2024-02 shard 0 (Phase 4 sealed)",
                "license": "CC0-1.0",
                "source": "https://huggingface.co/datasets/Lichess/standard-chess-games",
                "use_in_release": "Training data for style head (Phase 3); sealed evaluation (Phase 4)",
                "status": "cleared",
                "notes": "Dataset card declares license cc0-1.0; raw parquet is not bundled.",
            },
            {
                "name": "Maxlegrec/ChessFENS",
                "version": "chessfens-00000.parquet (Phase 1/2 smoke training)",
                "license": "No license declared (Hugging Face dataset card has no license field)",
                "source": "https://huggingface.co/datasets/Maxlegrec/ChessFENS",
                "use_in_release": "Training source of the Phase 1/2 NNUE checkpoints bundled as weights",
                "status": "risk_flagged",
                "notes": "License metadata is absent as of 2026-12-17. Raw data is not bundled, but "
                         "the derived NNUE weights cannot be confirmed redistributable. Replace with a "
                         "CC0-1.0 source (Lichess games + self-play) and retrain before public or "
                         "commercial redistribution.",
            },
            {
                "name": "Stockfish 19 (external gauntlet opponent only)",
                "version": "sf_19 linux-x86-64-universal",
                "license": "GPL-3.0",
                "source": "https://github.com/official-stockfish/Stockfish/releases/tag/sf_19",
                "use_in_release": "Not bundled; downloaded under tools/stockfish for evaluation only",
                "status": "cleared_for_eval_only",
                "notes": "Used as a separate process for testing; not linked with or shipped in the release.",
            },
            {
                "name": "python-chess",
                "version": "1.999",
                "license": "GPL-3.0+",
                "use_in_release": "Development/test tooling only (gauntlet, tests); not imported by release UCI runtime",
                "status": "cleared_for_tooling",
                "notes": "Runtime UCI path imports numpy only; python-chess is not bundled.",
            },
            {
                "name": "numpy",
                "version": "2.4.6",
                "license": "BSD-3-Clause (with bundled 0BSD/MIT/Zlib/CC0 components)",
                "use_in_release": "Runtime dependency (not bundled; user installs)",
                "status": "cleared",
            },
            {
                "name": "PyTorch / pyyaml / pyarrow / datasets",
                "version": "2.16.0+cpu / 6.0.4 / 26.0.1 / 5.2.0",
                "license": "Apache-2.0/BSD-style; MIT; Apache-2.0; Apache-2.0",
                "use_in_release": "Training and evaluation tooling only (not bundled, not needed at runtime)",
                "status": "cleared_for_tooling",
            },
        ],
        "bundled_weights": {k: {"path": str(v), "sha256": sha256_file(ROOT / v)}
                             for k, v in weights.items()},
        "conclusion": (
            "Style head weights and evaluation data are CC0-based. The primary/secondary NNUE "
            "weights derive from a dataset with no declared license; they are flagged for replacement "
            "before public redistribution. External engines and tooling are not bundled."
        ),
    }


def write_phase4_metrics(metrics: dict | None = None, verify: dict | None = None) -> dict:
    metrics = metrics or _summarize_metrics()
    payload = {
        "phase": 4,
        "name": "NovaZero1_GMStyle",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "human_eval_public": metrics.get("phase4_public_human_eval"),
        "sealed_test": metrics.get("phase4_sealed_test"),
        "external_gauntlet": metrics.get("phase4_external_gauntlet"),
        "release_verify": verify if verify is not None else _load_json(
            ROOT / "artifacts/phase4/release_verify.json"),
        "sources": {
            "human_eval": "artifacts/phase4/human_eval.json",
            "sealed_results": "artifacts/phase4/sealed_results.json",
            "gauntlet": "artifacts/phase4/gauntlet.json",
            "release_verify": "artifacts/phase4/release_verify.json",
        },
    }
    path = ROOT / "artifacts/phase4/metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))
    return payload


def _model_card(cfg: dict, weights: dict, audits: dict, metrics: dict, git_commit: str,
                release_files: dict) -> dict:
    name = cfg.get("name", "NovaZero1_GMStyle")
    return {
        "name": name,
        "version": cfg.get("model_card_version", "1.0.0"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": {
            "uci_id_name": name,
            "binary": "NovaZero1_GMStyle",
            "architecture": (
                "Hybrid: C++17 native NNUE-policy/value engine with PVS + transposition table + "
                "quiescence, Gumbel/PUCT self-play support, root uncertainty/ensemble verification, "
                "and a Python UCI layer applying a style/per-position-type decision head within a "
                "verified objective margin (40 cp default)."
            ),
            "search": {
                "default_time_management": "UCI movetime or clock/increment budget split 45% main / 20% verification / overhead",
                "default_objective_margin_cp": 40,
                "default_search_depth_limit": 64,
                "transposition_table": "persistent per-process, Hash option (MB)",
            },
        },
        "models": {
            "nnue_primary": {
                "path": weights["primary"],
                "sha256": sha256_file(ROOT / weights["primary"]),
                "architecture": "HalfKP-style 40961-feature embedding, H=128, H2=64 hidden, 3 WDL + 1858 policy outputs (incremental AVX2 native evaluator)",
                "training_data": "Phase 1/2: Maxlegrec/ChessFENS smoke rows (20k) + Phase 2 RL self-play replay",
                "seed": 7,
                "source_artifacts": "artifacts/smoke/model.pt -> artifacts/rl_smoke/promoted/model.pt",
            },
            "nnue_secondary": {
                "path": weights["secondary"],
                "sha256": sha256_file(ROOT / weights["secondary"]),
                "architecture": "Same NNUE architecture as primary; used for ensemble disagreement/verification",
                "training_data": "Phase 1: Maxlegrec/ChessFENS smoke rows (20k)",
                "seed": 7,
            },
            "style_head": {
                "path": weights["style"],
                "sha256": sha256_file(ROOT / weights["style"]),
                "architecture": "Numpy style/condition network: 32 position features -> H=128 MLP -> 1858 human-move policy + 5 position-type classes",
                "training_data": "Phase 3: Lichess/standard-chess-games 2024-01 shards 0-2, CC0-1.0, 2400+ titled games (2,875 games / 184,131 positions), game-level split",
                "seed": 1234,
                "source_artifacts": "artifacts/phase3/style/style_net.pt -> style_net.npz",
            },
        },
        "training_data_summary": {
            "phase1_nnue_smoke": {
                "source": "Maxlegrec/ChessFENS (no license declared)",
                "rows": 20000, "train_val_test": "80/10/10 split from artifacts/data_smoke",
            },
            "phase3_style_head": {
                "source": "Lichess/standard-chess-games 2024-01 shards 0-2 (CC0-1.0)",
                "games": 2875, "positions": 184131, "split": "game-level train/val/test",
            },
            "phase4_sealed_test": {
                "source": "Lichess/standard-chess-games 2024-02 shard 0 (CC0-1.0)",
                "positions": 4000, "games": 158, "one_shot": True,
            },
        },
        "evaluation": {
            "metric_that_counts": (
                "Human-likeness: GM move top-1/top-3 agreement by phase against held-out GM "
                "moves, style-head position-type accuracy/macro-F1, hybrid margin-violation and "
                "self-harm rate vs deeper verifier, style deviation/top-3 consistency; strength: "
                "external Stockfish gauntlet Elo with SPRT LLR."
            ),
            "baselines": (
                "Uniform-over-legal for move agreement; objective NNUE policy head for move "
                "agreement and objective search best move for self-harm; constant prior and "
                "uniform policy for Phase 1 evaluator."
            ),
            "results": metrics,
            "pre_registration": {
                "doc": "docs/novazero/research/PHASE4_PREREGISTRATION.md",
                "sealed_sha256": "e158c866f3956879df9ca7cc5df7d80b4abe7692a558ea11b8d1998521efda6f",
                "thresholds_passed": (
                    metrics.get("phase4_sealed_test", {}).get("passed")
                    if metrics.get("phase4_sealed_test") else None
                ),
            },
        },
        "intended_use": [
            "Research and education on hybrid neural chess engines and human-like move modelling.",
            "Local analysis, engine-vs-engine testing, and reproducibility of NovaZero phases 1-4.",
        ],
        "out_of_scope": [
            "Online rated play or any use that violates a platform's engine-assistance rules.",
            "Claims of superhuman strength: weights are smoke-scale and gauntlet results are modest/negative vs Stockfish.",
            "Commercial redistribution while the ChessFENS-derived NNUE weights carry an undeclared license.",
        ],
        "limitations": [
            "NNUE weights were trained on a 20k-row smoke split on CPU, not full-scale self-play; playing strength is low.",
            "Style head was trained on a 184k-position subset; per-phase agreement is much stronger in openings than middlegames.",
            "Timing overhead was controlled by persistent transposition table and 45%/20% budget split; very short movetimes (<20 ms) may still overshoot.",
            "Sealed test set is drawn from Lichess 2400+ titled games; results do not establish strength against other populations.",
        ],
        "ethical_notes": (
            "Released as an open research artifact for local evaluation. Do not use to cheat in "
            "online or over-the-board events. Flagged data-license risk must be resolved before "
            "public redistribution."
        ),
        "license_audit": audits,
        "reproducibility": {
            "git_commit": git_commit,
            "release_files_sha256": release_files,
            "manifest": "manifest.json",
        },
    }


def _model_card_md(card: dict) -> str:
    lines = [
        f"# {card['name']} — Model Card",
        "",
        f"Version {card['version']} · created {card['created_utc']}",
        "",
        "## Engine",
        "",
        card["engine"]["architecture"],
        "",
        f"- Default objective margin: {card['engine']['search']['default_objective_margin_cp']} cp",
        f"- Time management: {card['engine']['search']['default_time_management']}",
        "",
        "## Models and checkpoint hashes",
        "",
    ]
    for k, m in card["models"].items():
        lines += [
            f"### {k}",
            "",
            f"- Path: `{m['path']}`",
            f"- SHA-256: `{m['sha256']}`",
            f"- Architecture: {m['architecture']}",
            f"- Training data: {m['training_data']}",
            "",
        ]
    lines += ["## Evaluation results", ""]
    ev = card["evaluation"]
    lines += [f"Metric that counts: {ev['metric_that_counts']}", "",
              f"Baselines: {ev['baselines']}", ""]
    sealed = ev["results"].get("phase4_sealed_test")
    if sealed:
        lines += [
            "### Sealed test set (opened once)",
            "",
            f"- Passed pre-registered thresholds: **{sealed['passed']}**",
            f"- Opened: {sealed['opened_utc']}; sealed SHA-256 `{sealed['sealed_sha256']}`",
            "",
            "| Metric | Value |",
            "|---|---|",
        ]
        so = sealed["style_head_overall"]
        oo = sealed["objective_policy_overall"]
        lines += [
            f"| Style GM top-1 agreement (n={so['n']}) | {so['top1']:.4f} |",
            f"| Style GM top-3 agreement | {so['top3']:.4f} |",
            f"| Uniform baseline top-1 / top-3 | {so['uniform_baseline']['top1']:.4f} / {so['uniform_baseline']['top3']:.4f} |",
            f"| Objective policy GM top-1 / top-3 | {oo['top1']:.4f} / {oo['top3']:.4f} |",
            f"| Style top-1 opening / middlegame / endgame | "
            + " / ".join(f"{sealed['by_phase'][p]['style_top1']:.4f}" for p in ("opening", "middlegame", "endgame")) + " |",
            f"| Type-head accuracy / macro-F1 | {sealed['type_head']['accuracy']:.4f} / {sealed['type_head']['macro_f1']:.4f} |",
            f"| Hybrid margin-violation rate | {sealed['no_self_harm']['hybrid_margin_violation_rate']:.4f} |",
            f"| Hybrid self-harm rate (>150 cp) | {sealed['no_self_harm']['hybrid_self_harm_rate']:.4f} |",
            f"| Hybrid vs objective mean loss (cp) | {sealed['no_self_harm']['hybrid_mean_loss_cp']:.2f} vs {sealed['no_self_harm']['objective_mean_loss_cp']:.2f} |",
            f"| Hybrid style top-3 rate / deviation rate | {sealed['hybrid_style']['style_top3_rate_overall']:.4f} / {sealed['hybrid_style']['style_deviation_rate_overall']:.4f} |",
            "",
        ]
    gauntlet = ev["results"].get("phase4_external_gauntlet")
    if gauntlet:
        lines += ["### External gauntlet (Stockfish 19, fixed 50 ms/move, colour-swapped openings)", ""]
        sp = gauntlet.get("sprt", {})
        lines += [f"SPRT: elo0={sp.get('elo0')}, elo1={sp.get('elo1')}, alpha={sp.get('alpha')}, beta={sp.get('beta')} (bounds {sp.get('lower')}..{sp.get('upper')})", "",
                  "| Opponent | Games | W/D/L | Score | Elo est. ± 95% CI | LLR | SPRT | Forfeits | Timing overruns |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for o in gauntlet.get("opponents", []):
            ci = o.get("elo_ci95_halfwidth")
            ci_str = f"± {ci}" if ci is not None else "(CI undefined)"
            lines.append(
                f"| {o['name']} | {o['games']} | {o['wins']}/{o['draws']}/{o['losses']} | "
                f"{o['score']:.3f} | {o['elo_estimate']:+.1f} {ci_str} | "
                f"{o['llr']:.3f} | {o['sprt_decision']} | {o['forfeits_or_illegal']} | {o['nova_timing_overruns']} |"
            )
        lines.append("")
    lines += ["## Intended use", ""] + [f"- {x}" for x in card["intended_use"]] + [
        "", "## Out of scope", ""] + [f"- {x}" for x in card["out_of_scope"]] + [
        "", "## Limitations", ""] + [f"- {x}" for x in card["limitations"]] + [
        "", "## Ethics", "", card["ethical_notes"], ""]
    return "\n".join(lines)


def _license_md(audit: dict) -> str:
    lines = [
        "# License audit — NovaZero1_GMStyle",
        "",
        f"Audited {audit['audited_utc']}.",
        "",
        "| Component | License | Use in release | Status | Notes |",
        "|---|---|---|---|---|",
    ]
    for c in audit["components"]:
        lines.append(
            f"| {c['name']} ({c.get('version', '')}) | {c['license']} | {c['use_in_release']} | "
            f"{c['status']} | {c.get('notes', '')} |"
        )
    lines += ["", "## Conclusion", "", audit["conclusion"], "", "## Bundled weight hashes", ""]
    for k, v in audit["bundled_weights"].items():
        lines.append(f"- {k}: `{v['path']}` — `{v['sha256']}`")
    lines.append("")
    return "\n".join(lines)


def _readme_md(cfg: dict, card: dict) -> str:
    name = card["name"]
    return f"""# {name} — UCI chess engine release

{name} is the Phase 4 release of the NovaZero hybrid chess engine: a C++17 NNUE
search with a Python UCI layer that blends objective play (verified margin of 40 cp)
with a human-GM style head trained on CC0 Lichess 2400+ titled games.

## Requirements

- Linux x86-64 with AVX2 (the bundled native library was compiled with `-mavx2 -mfma`).
- Python 3.11+ with `numpy` (runtime). No PyTorch, no python-chess needed.

## Run

```bash
./NovaZero1_GMStyle
```

or drive it from any UCI GUI / `cutechess-cli` / `python-chess`:

```bash
python3 - <<'PY'
import subprocess
p = subprocess.Popen(["./NovaZero1_GMStyle"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
for cmd in ["uci", "isready", "position startpos moves e2e4 e7e5", "go movetime 100", "quit"]:
    p.stdin.write(cmd + "\\n"); p.stdin.flush()
print(p.communicate()[0])
PY
```

## UCI identity and options

- `id name {name}` · `id author NovaZero1`
- `UseStyle` (check, default true): enable the style decision layer. Set false for
  objective-only play.
- `StyleWeight` (spin 0..300, default 100 = 1.0): weight of the human-GM move prior
  among moves inside the objective margin.
- `ObjectiveMarginCp` (spin 0..500, default 40): maximum objective score loss (centipawns)
  allowed for a style choice. Every style move is re-verified; if verification fails,
  the objective best move is played.
- `RiskAversion` (spin 0..200, default 50 = 0.5): risk penalty for uncertain lines.
- `RefineRootMoves` (spin 0..64, default 16): root moves refined for candidate selection.
- `PolicyOrdering` (check, default false): use the policy head to order moves in search.
- `Depth` (spin 1..64, default 64): depth cap for time-limited searches.
- `Move Overhead` (spin ms, default 15): extra safety margin subtracted from the clock.
- `Hash` (spin MB, default 16): transposition table size (mapped to persistent TT bits).
- `Threads` (spin, default 1): accepted for compatibility; search is single-threaded.

## Time management

For `go movetime M` (or clocks `wtime/btime/winc/binc`), the engine reserves the
`Move Overhead` and splits the remaining budget: 45% main iterative-deepening search,
up to 20% for the first move verification, up to 20% for a fallback verification.
In the Phase 4 gauntlet at 50 ms/move, all moves stayed within 1.5x budget + 20 ms.

## Files

- `NovaZero1_GMStyle` — launcher script.
- `novazero/` — UCI runtime package (`uci.py`, `hybrid.py`, `style.py`, `native.py`,
  `board.py`, `encoding.py`, `features.py`).
- `native/` — C++17 source, Makefile and prebuilt `libnovazero.so`.
- `weights/` — NNUE primary/secondary and style-head weights.
- `MODEL_CARD.md` / `MODEL_CARD.json` — model card and measured metrics.
- `LICENSES.md` / `license_audit.json` — license audit (read the flagged risk).
- `manifest.json` — file hashes, source checkpoint hashes, environment and repro commands.
- `reproduce/` — frozen configs from Phases 1-4.

## Known limitations and license warning

- Smoke-scale NNUE weights (20k training rows on CPU) give modest strength. See
  `MODEL_CARD.md` for the external Stockfish gauntlet numbers; they are reported as
  measured, including losses.
- The NNUE weights derive from Maxlegrec/ChessFENS, whose Hugging Face card declares no
  license. Do not redistribute publicly until that data provenance is replaced with a
  CC0 source and retrained (see `LICENSES.md`).
- Do not use this engine to cheat in online games.
"""


def build_release(cfg: dict) -> dict:
    t0 = time.time()
    name = cfg.get("name", "NovaZero1_GMStyle")
    out_dir = ROOT / cfg.get("release_dir", f"release/{name}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "novazero").mkdir(parents=True)
    (out_dir / "native").mkdir(parents=True)
    (out_dir / "weights").mkdir(parents=True)
    (out_dir / "reproduce").mkdir(parents=True)

    # Runtime package.
    for mod in RUNTIME_MODULES:
        shutil.copy2(ROOT / "novazero" / mod, out_dir / "novazero" / mod)
    # Native library and sources (keep .so newer than sources so build_if_needed is a no-op).
    for f in ["api.cpp", "board.hpp", "nnue.hpp", "search.hpp", "mcts.hpp", "Makefile",
              "libnovazero.so"]:
        if (ROOT / "native" / f).exists():
            shutil.copy2(ROOT / "native" / f, out_dir / "native" / f)
    now = time.time()
    os.utime(out_dir / "native" / "libnovazero.so", (now, now))
    for f in (ROOT / "native").iterdir():
        if f.name == "libnovazero.so" or f.name in ("api.cpp", "board.hpp", "nnue.hpp",
                                                    "search.hpp", "mcts.hpp", "Makefile"):
            continue
        if f.is_file():
            shutil.copy2(f, out_dir / "native" / f.name)
    # Weights with descriptive names.
    weights_src = cfg["weights"]
    weight_map = {
        "primary": (weights_src["primary"], "weights/nnue_primary.npz"),
        "secondary": (weights_src["secondary"], "weights/nnue_secondary.npz"),
        "style": (weights_src["style"], "weights/style_head.npz"),
    }
    for _, (src, dst) in weight_map.items():
        shutil.copy2(ROOT / src, out_dir / dst)
    # Frozen configs for reproduction.
    for c in cfg.get("configs", []):
        p = ROOT / c
        if p.exists():
            shutil.copy2(p, out_dir / "reproduce" / p.name)

    launcher = out_dir / "NovaZero1_GMStyle"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        'DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'PYTHON_BIN="${NOVAZERO_PYTHON:-python3}"\n'
        'export PYTHONPATH="$DIR${PYTHONPATH:+:$PYTHONPATH}"\n'
        'exec "$PYTHON_BIN" -m novazero.uci \\\n'
        '  --model "$DIR/weights/nnue_primary.npz" \\\n'
        '  --second-model "$DIR/weights/nnue_secondary.npz" \\\n'
        '  --style "$DIR/weights/style_head.npz" \\\n'
        f'  --name "{name}" "$@"\n'
    )
    launcher.chmod(0o755)

    metrics = _summarize_metrics()
    phase4_metrics = write_phase4_metrics(metrics)
    (out_dir / "metrics.json").write_text(json.dumps(phase4_metrics, indent=1))
    audits = _license_audit(weights_src)
    try:
        git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                    capture_output=True, check=True).stdout.strip()
        git_dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True,
                                        capture_output=True).stdout.strip())
    except Exception:
        git_commit, git_dirty = "unknown", None

    # Preliminary release file hashes (everything except generated docs/manifest).
    files_snapshot = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name not in ("manifest.json", "MODEL_CARD.md", "MODEL_CARD.json",
                                          "LICENSES.md", "license_audit.json", "README.md"):
            files_snapshot[str(p.relative_to(out_dir))] = sha256_file(p)

    card = _model_card(cfg, weights_src, audits, metrics, git_commit, files_snapshot)
    (out_dir / "MODEL_CARD.json").write_text(json.dumps(card, indent=1))
    (out_dir / "MODEL_CARD.md").write_text(_model_card_md(card))
    (out_dir / "LICENSES.md").write_text(_license_md(audits))
    (out_dir / "license_audit.json").write_text(json.dumps(audits, indent=1))
    (out_dir / "README.md").write_text(_readme_md(cfg, card))

    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "packages": {},
    }
    try:
        import numpy
        env_info["packages"]["numpy"] = numpy.__version__
    except Exception:
        pass
    try:
        import torch
        env_info["packages"]["torch"] = torch.__version__
        env_info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass

    manifest = {
        "name": name,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "git_working_tree_dirty": git_dirty,
        "engine_uci_name": name,
        "environment": env_info,
        "checkpoint_hashes": {
            k: {"source_artifact": str(v), "sha256": sha256_file(ROOT / v)}
            for k, v in weights_src.items()
        },
        "native_library_sha256": sha256_file(ROOT / cfg.get("native_lib", "native/libnovazero.so")),
        "data_sources": {
            "phase2_nnue_training": {
                "dataset": "Maxlegrec/ChessFENS",
                "url": "https://huggingface.co/datasets/Maxlegrec/ChessFENS",
                "file": "chessfens-00000.parquet",
                "license": "none declared (flagged)",
            },
            "phase3_style_training": {
                "dataset": "Lichess/standard-chess-games",
                "month": "2024-01", "shards": [0, 1, 2],
                "url": "https://huggingface.co/datasets/Lichess/standard-chess-games",
                "license": "CC0-1.0",
                "config": "configs/phase3_style.yaml",
            },
            "phase4_sealed_test": {
                "dataset": "Lichess/standard-chess-games",
                "month": "2024-02", "shard": "train-00000-of-00388.parquet",
                "parquet_sha256": "7b272ea248053d081cf981bf574ac1157c019f74dfeb72d53ec84497d64e21c3",
                "npz_sha256": "e158c866f3956879df9ca7cc5df7d80b4abe7692a558ea11b8d1998521efda6f",
                "license": "CC0-1.0", "opened_once": True,
            },
            "external_gauntlet": {
                "engine": "Stockfish 19 (GPL-3.0, not bundled)",
                "url": "https://github.com/official-stockfish/Stockfish/releases/tag/sf_19",
            },
        },
        "reproduction_commands": {
            "phase1_smoke_training": "python -m novazero.train --config configs/smoke.yaml",
            "phase1_eval": "python -m novazero.evaluate --config configs/smoke.yaml",
            "phase2_rl_smoke": "python -m novazero.rl --config configs/rl_smoke.yaml",
            "phase3_style_head": "python -m novazero.style --config configs/phase3_style.yaml",
            "phase3_ablation": "python -m novazero.phase3_ablation --config configs/phase3_ablation.yaml",
            "phase4_human_eval": "python -m novazero.human_eval --config configs/phase4_human_eval.yaml",
            "phase4_sealed_build": "python -m novazero.sealed build --config configs/phase4_sealed.yaml",
            "phase4_sealed_open": "python -m novazero.sealed open --config configs/phase4_prereg.yaml",
            "phase4_gauntlet": "python -m novazero.gauntlet --config configs/phase4_gauntlet.yaml",
            "phase4_release": "python -m novazero.release --config configs/phase4_release.yaml --verify",
            "tests": "python -m pytest -q",
        },
        "full_gpu_training_note": (
            "Full-scale NNUE training was not run here (4 CPU cores, no GPU). "
            "Command on 1x A100 80GB: python -m novazero.train --config configs/full.yaml "
            "(download parquet shards from Hugging Face first)."
        ),
        "release_files": {},
        "metrics_snapshot": metrics,
    }
    release_files = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            release_files[str(p.relative_to(out_dir))] = {
                "sha256": sha256_file(p), "size": p.stat().st_size,
            }
    manifest["release_files"] = release_files
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[release] built {out_dir} with {len(release_files)} files in {time.time() - t0:.2f}s",
          flush=True)
    return manifest


def verify_release(cfg: dict) -> dict:
    name = cfg.get("name", "NovaZero1_GMStyle")
    out_dir = ROOT / cfg.get("release_dir", f"release/{name}")
    manifest = json.loads((out_dir / "manifest.json").read_text())
    checks = []
    all_ok = True
    for rel, info in manifest["release_files"].items():
        p = out_dir / rel
        ok = p.exists() and sha256_file(p) == info["sha256"]
        all_ok = all_ok and ok
        checks.append({"file": rel, "exists_and_hash_ok": bool(ok)})
    listed = set(manifest["release_files"])
    actual = {str(p.relative_to(out_dir)) for p in out_dir.rglob("*")
              if p.is_file() and p.name != "manifest.json"}
    generated_cache = sorted(rel for rel in actual if is_generated_python_cache(rel))
    actual -= set(generated_cache)
    extra = sorted(actual - listed)
    # UCI handshake and legal move from a neutral working directory.
    exe = out_dir / name
    proc = subprocess.run(
        [str(exe)], input="uci\nisready\nposition startpos moves e2e4 e7e5\ngo movetime 50\nquit\n",
        text=True, capture_output=True, timeout=60, cwd="/tmp",
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    lines = proc.stdout.splitlines()
    id_ok = f"id name {name}" in lines
    ready_ok = "readyok" in lines
    best = [ln for ln in lines if ln.startswith("bestmove ")]
    bestmove = best[0].split()[1] if best else None
    legal_ok = False
    if bestmove:
        from . import board as B
        bd = B.Board(B.START_FEN)
        for mv in ("e2e4", "e7e5"):
            for m in bd.legal_moves():
                if B.move_uci(m) == mv:
                    bd.make_move(m)
                    break
        legal_ok = any(B.move_uci(m) == bestmove for m in bd.legal_moves())
    uci_ok = id_ok and ready_ok and legal_ok and proc.returncode == 0
    report = {
        "release_dir": str(out_dir),
        "name": name,
        "manifest_hash_checks_total": len(checks),
        "manifest_all_hashes_ok": bool(all_ok and not extra),
        "unlisted_files": extra,
        "ignored_generated_cache_files": generated_cache,
        "uci_output": proc.stdout,
        "uci_stderr": proc.stderr,
        "uci_returncode": proc.returncode,
        "uci_id_ok": id_ok,
        "uci_ready_ok": ready_ok,
        "uci_bestmove": bestmove,
        "uci_legal_move": legal_ok,
        "uci_ok": bool(uci_ok),
        "passed": bool(all_ok and not extra and uci_ok),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if not args.verify_only:
        build_release(cfg)
    if args.verify or args.verify_only:
        report = verify_release(cfg)
        out = ROOT / cfg.get("verify_report", "artifacts/phase4/release_verify.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
        write_phase4_metrics(verify=report)
        print(f"[release] verify passed={report['passed']} "
              f"hashes_ok={report['manifest_all_hashes_ok']} uci_ok={report['uci_ok']} "
              f"bestmove={report['uci_bestmove']}")
        if not report["passed"]:
            print(json.dumps({k: report[k] for k in (
                "unlisted_files", "uci_stderr", "uci_returncode", "uci_bestmove")}, indent=1))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
