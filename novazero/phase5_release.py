"""Phase 5 release candidate builder and verifier (NovaZero2_GMStyle).

Builds release/<name>/ with the UCI runtime, native library, primary/secondary NNUE
weights and style head, model card, license audit and manifest; then verifies hashes
and a UCI handshake from a neutral working directory.

Usage:
  python -m novazero.phase5_release --config configs/phase5_release.yaml build
  python -m novazero.phase5_release --config configs/phase5_release.yaml verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .release import RUNTIME_MODULES, is_generated_python_cache, sha256_file

ROOT = Path(__file__).resolve().parent.parent
PHASE5_RUNTIME = RUNTIME_MODULES + ["model_eval.py"]
NATIVE_FILES = ["api.cpp", "board.hpp", "mcts.hpp", "nnue.hpp", "search.hpp", "Makefile", "libnovazero.so"]


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _launcher(name: str) -> str:
    return f"""#!/usr/bin/env bash
DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
PYTHON_BIN="${{NOVAZERO_PYTHON:-python3}}"
export PYTHONPATH="$DIR${{PYTHONPATH:+:$PYTHONPATH}}"
exec "$PYTHON_BIN" -m novazero.uci \\
  --model "$DIR/weights/nnue_primary.npz" \\
  --second-model "$DIR/weights/nnue_secondary.npz" \\
  --style "$DIR/weights/style_head.npz" \\
  --name "{name}" "$@"
"""


def _readme(cfg: dict) -> str:
    name = cfg["name"]
    return f"""# {name} — NovaZero Phase 5 UCI engine

{name} is the Phase 5 release candidate of the NovaZero hybrid chess engine: a C++17
NNUE search (HalfKP + shared piece-square features, WDL + policy heads) with a Python
UCI layer that blends objective play with a human-GM style head.

## Requirements

- Linux x86-64 with AVX2 and OpenMP
- Python 3.11+ with numpy only (no PyTorch, no python-chess needed at runtime)

## Run

```bash
./{name}
```

UCI options include UseStyle, StyleWeight, ObjectiveMarginCp, PolicyOrdering, Depth,
Move Overhead, Hash and Threads. Without a GUI:

```bash
printf 'uci\\nisready\\nposition startpos\\ngo movetime 200\\nquit\\n' | ./{name}
```

## Contents

- `{name}` — UCI launcher
- `weights/nnue_primary.npz`, `weights/nnue_secondary.npz`, `weights/style_head.npz`
- `novazero/` — runtime package; `native/` — C++ sources and prebuilt `libnovazero.so`
- `MODEL_CARD.md`, `LICENSE_AUDIT.md`, `manifest.json`
"""


def _license_audit(cfg: dict, weights: dict) -> str:
    lines = [
        f"# License audit — {cfg['name']}",
        "",
        f"Audited {datetime.now(timezone.utc).isoformat(timespec='seconds')}.",
        "",
        "| Component | License | Use in release | Status | Notes |",
        "|---|---|---|---|---|",
        "| NovaZero project code (Python + C++17 native engine) | Not declared in repository | Bundled runtime and native library | action_needed | Add a project LICENSE before public redistribution. |",
        "| Lichess/standard-chess-games (CC0-1.0) | CC0-1.0 | Phase 5 primary/secondary NNUE training data (4 shards, 2024-01/2024-02) | cleared | Dataset card declares cc0-1.0; raw parquet is not bundled. Phase 5 weights are trained only on CC0 data (no ChessFENS rows). |",
        "| Phase 3 style head weights | Derived from CC0 Lichess data | Bundled style_head.npz | cleared | Same CC0 Lichess source; no ChessFENS rows. |",
        "| Stockfish 19 (evaluation opponent only) | GPL-3.0 | Not bundled; external process for matches | cleared_for_eval_only | Not linked or shipped. |",
        "",
        "## Bundled weight hashes",
        "",
    ]
    for key, info in weights.items():
        lines.append(f"- {key}: `{info['path']}` — `{info['sha256']}`")
    lines.append("")
    return "\n".join(lines)


def _model_card(cfg: dict, weights: dict, metrics: dict) -> str:
    name = cfg["name"]
    arch = cfg.get("architecture", {})
    lines = [
        f"# Model card — {name}",
        "",
        f"Phase 5 release candidate built {datetime.now(timezone.utc).isoformat(timespec='seconds')}.",
        "",
        "## Architecture",
        "",
        f"- Features: {arch.get('features')} (corrected HalfKP slots 0..4/5..9 + shared piece-square block of 640; 41600 used + 1 pad)",
        f"- Hidden: H={arch.get('hidden')}, H2={arch.get('hidden2')}; heads: 3-class WDL and 1858-move policy",
        "- Native: C++17 alpha-beta PVS with transposition table, quiescence, LMR, killers/history; incremental AVX2 NNUE accumulator",
        "- Hybrid: objective search plus optional style-guided root selection with cp-margin verification",
        "",
        "## Weights",
        "",
    ]
    for key, info in weights.items():
        lines.append(f"- {key}: `{info['path']}` sha256 `{info['sha256']}`")
    lines += ["", "## Training data", ""]
    for item in cfg.get("data", []):
        lines.append(f"- {item}")
    lines += ["", "## Evaluation", ""]
    if metrics.get("frozen_test"):
        lines += [
            "Frozen player-disjoint test split (n=7064) and Phase 4 sealed human set:",
            "",
            "| Model | WDL CE | WDL acc | WDL ECE | Policy CE | Policy top-1 | Policy top-3 | Sealed top-1 | Sealed top-3 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for mname, entry in metrics["frozen_test"].items():
            w = entry["wdl"]
            p = entry.get("policy") or {}
            s = metrics.get("sealed_policy", {}).get(mname, {})
            def fmt(x, nd=4):
                return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "-"
            lines.append(
                f"| {mname} | {fmt(w['wdl_logloss'])} | {fmt(w['wdl_accuracy'], 3)} | {fmt(w['wdl_ece15'], 3)} | "
                f"{fmt(p.get('policy_ce'))} | {fmt(p.get('policy_top1'), 3)} | {fmt(p.get('policy_top3'), 3)} | "
                f"{fmt(s.get('policy_top1'), 3)} | {fmt(s.get('policy_top3'), 3)} |"
            )
        lines.append("")
    if metrics.get("calibration"):
        lines += ["## WDL calibration", ""]
        for mname, c in metrics["calibration"].items():
            lines.append(f"- {mname}: temperature T={c['temperature']:.3f} (val CE {c['val_ce_before']:.4f} -> {c['val_ce_after']:.4f}; test CE {c['test_ce_before']:.4f} -> {c['test_ce_after']:.4f})")
        lines.append("")
    if metrics.get("gauntlet"):
        g = metrics["gauntlet"]
        lines += ["## Playing-strength matches", "",
                  f"Time control: {g.get('time_control')}", "",
                  "| Opponent | Games | W/D/L | Score | Elo est. ± CI | SPRT | Forfeits | Overruns |",
                  "|---|---|---|---|---|---|---|---|"]
        for o in g.get("opponents", []):
            ci = o.get("elo_ci95_halfwidth")
            ci_str = f"±{ci:.1f}" if isinstance(ci, (int, float)) else "n/a"
            lines.append(f"| {o['name']} | {o['games']} | {o['wins']}/{o['draws']}/{o['losses']} | "
                         f"{o['score']:.3f} | {o['elo_estimate']:+.1f} {ci_str} | {o.get('sprt_decision')} | "
                         f"{o.get('forfeits_or_illegal', 0)} | {o.get('nova_timing_overruns', 0)} |")
        lines.append("")
    if metrics.get("human_eval"):
        h = metrics["human_eval"]
        lines += ["## Human-likeness (Phase 3 held-out split)", "",
                  f"- Style top-1/top-3: {h.get('style_top1')} / {h.get('style_top3')}",
                  f"- Objective policy top-1/top-3: {h.get('objective_top1')} / {h.get('objective_top3')}",
                  f"- Source: {h.get('source')}", ""]
    if metrics.get("search_ablation"):
        sa = metrics["search_ablation"]
        lines += ["## Search component ablation (fixed node budget self-play)", "", "Source: `artifacts/phase5/search_ablation.json`", ""]
        for exp in sa.get("experiments", []):
            for vname, rec in exp.get("variants", {}).items():
                lines.append(f"- {exp['name']} / {vname}: +{rec['wins']}={rec['draws']}-{rec['losses']} "
                             f"(Elo {rec['elo']:+.1f} ±{rec['elo_ci95']:.1f}, SPRT {rec['sprt_decision']})")
        lines.append("")
    lines += [
        "## Intended use", "",
        "- Research and evaluation of hybrid neural chess engines.",
        "- UCI play against other engines and analysis of its human-like style mode.",
        "",
        "## Out of scope", "",
        "- Tournament or commercial distribution without a project LICENSE and independent strength testing.",
        "- Claims of grandmaster-level playing strength: CPU-budget training on 4 CC0 shards is small-scale.",
        "",
        "## Limitations", "",
        "- Training data covers four Lichess CC0 shards (~169k positions, 8,828 games); GM-vs-GM games are rare in these shards (3 games).",
        "- Full-scale GPU training is prepared (`configs/phase5_train_gpu.yaml`) but was not run here (no GPU).",
        "- WDL calibration temperature is fit on the player-disjoint validation split; see calibration section.",
        "- Style head is the Phase 3 style model (trained on CC0 Lichess 2400+ titled games); it is not retrained in Phase 5.",
        "",
        "## Ethics", "",
        "Weights are derived solely from CC0-1.0 Lichess games and project self-play/evaluation. No personal data is bundled.",
        "",
    ]
    return "\n".join(lines)


def build(config: dict) -> dict:
    name = config["name"]
    out_dir = ROOT / config.get("release_dir", f"release/{name}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "novazero").mkdir(parents=True)
    (out_dir / "native").mkdir(parents=True)
    (out_dir / "weights").mkdir(parents=True)
    for mod in PHASE5_RUNTIME:
        src = ROOT / "novazero" / mod
        if src.exists():
            shutil.copy2(src, out_dir / "novazero" / mod)
    for fname in NATIVE_FILES:
        src = ROOT / config.get("native_dir", "native") / fname
        if src.exists():
            shutil.copy2(src, out_dir / "native" / fname)
    weights = {}
    for key, src_rel, dst_name in [
        ("primary", config["weights"]["primary"], "weights/nnue_primary.npz"),
        ("secondary", config["weights"]["secondary"], "weights/nnue_secondary.npz"),
        ("style", config["weights"]["style"], "weights/style_head.npz"),
    ]:
        src = ROOT / src_rel
        dst = out_dir / dst_name
        shutil.copy2(src, dst)
        weights[key] = {"source": src_rel, "path": dst_name, "sha256": sha256_file(dst)}
    launcher = out_dir / name
    launcher.write_text(_launcher(name))
    launcher.chmod(0o755)
    metrics = {
        "frozen_test": _load(ROOT / "artifacts/phase5/eval/model_eval.json"),
        "calibration": (_load(ROOT / "artifacts/phase5/eval/calibration.json") or {}).get("models"),
        "gauntlet": _load(ROOT / "artifacts/phase5/gauntlet.json"),
        "human_eval": _load(ROOT / "artifacts/phase5/human_eval.json"),
        "search_ablation": _load(ROOT / "artifacts/phase5/search_ablation.json"),
    }
    if metrics["frozen_test"] and "frozen_test" in metrics["frozen_test"]:
        metrics["frozen_test"] = metrics["frozen_test"]["frozen_test"]
        metrics["sealed_policy"] = _load(ROOT / "artifacts/phase5/eval/model_eval.json").get("sealed_policy")
    human = metrics.get("human_eval")
    if human:
        ov = (human.get("metrics") or human).get("gm_move_agreement", {})
        if ov:
            style_head = ov.get("style_head", {}).get("overall", {})
            objective = ov.get("objective_policy", {}).get("overall", {})
            metrics["human_eval"] = {
                "style_top1": style_head.get("top1"), "style_top3": style_head.get("top3"),
                "objective_top1": objective.get("top1"), "objective_top3": objective.get("top3"),
                "source": "artifacts/phase5/human_eval.json",
            }
    (out_dir / "MODEL_CARD.md").write_text(_model_card(config, weights, metrics))
    (out_dir / "LICENSE_AUDIT.md").write_text(_license_audit(config, weights))
    (out_dir / "README.md").write_text(_readme(config))
    files = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[str(p.relative_to(out_dir))] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    manifest = {
        "name": name,
        "phase": "Phase 5",
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights": weights,
        "architecture": config.get("architecture"),
        "data": config.get("data", []),
        "release_files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return {"release_dir": str(out_dir.relative_to(ROOT)), "files": len(files), "weights": weights}


def verify(config: dict) -> dict:
    name = config["name"]
    out_dir = ROOT / config.get("release_dir", f"release/{name}")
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
    exe = out_dir / name
    proc = subprocess.run(
        [str(exe)], input="uci\nisready\nposition startpos moves e2e4 e7e5\ngo movetime 50\nquit\n",
        text=True, capture_output=True, timeout=90, cwd="/tmp",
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
        "release_dir": str(out_dir.relative_to(ROOT)),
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
    ap.add_argument("action", choices=["build", "verify"])
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.action == "build":
        report = build(cfg)
    else:
        report = verify(cfg)
        out = Path(cfg.get("verify_report", "artifacts/phase5/release_verify.json"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("uci_output", "checks")}, indent=1)[:2000])
    return 0 if (args.action == "build" or report.get("passed")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
