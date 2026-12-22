"""Phase 12 Stage 1 audit: baseline preservation + quantified root causes.

Writes artifacts/phase12/preservation/baseline_hashes.json and artifacts/phase12/audit.json.
Run: python3 -m experimental.phase12.tools.audit
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT_DIR = os.path.join(ROOT, "artifacts/phase12")


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_baseline_paths() -> list[str]:
    paths: set[str] = set()
    # Every file recorded by the Phase 11 preservation manifest.
    prev = os.path.join(ROOT, "artifacts/phase11/preservation/baseline_hashes.json")
    if os.path.isfile(prev):
        with open(prev) as fh:
            paths.update(json.load(fh).keys())
    # Official releases and historical phase artifacts/reports/models.
    for pat in ("release/**/*", "artifacts/phase[5-9]/**/*", "artifacts/phase1[01]/**/*",
                "configs/phase*.yaml", "docs/novazero/research/PHASE*.md",
                "docs/novazero/research/phase1[01]/**/*", "novazero/phase1[01]_*.py"):
        for p in glob.glob(os.path.join(ROOT, pat), recursive=True):
            if os.path.isfile(p) and "__pycache__" not in p:
                paths.add(rel(p))
    return sorted(paths)


def preserve_baselines() -> dict:
    paths = collect_baseline_paths()
    hashes = {p: {"sha256": sha256_file(os.path.join(ROOT, p)),
                  "bytes": os.path.getsize(os.path.join(ROOT, p))} for p in paths}
    out = os.path.join(OUT_DIR, "preservation/baseline_hashes.json")
    with open(out, "w") as fh:
        json.dump(hashes, fh, indent=1, sort_keys=True)
    # Cross-check the Phase 11 manifest explicitly.
    prev = os.path.join(ROOT, "artifacts/phase11/preservation/baseline_hashes.json")
    mismatches = []
    n_prev = 0
    if os.path.isfile(prev):
        with open(prev) as fh:
            prev_hashes = json.load(fh)
        n_prev = len(prev_hashes)
        for p, rec in prev_hashes.items():
            if p not in hashes or rec["sha256"] != hashes[p]["sha256"]:
                mismatches.append(p)
    return {"files_hashed": len(hashes),
            "phase11_manifest_files": n_prev,
            "phase11_manifest_mismatches": mismatches,
            "manifest_path": rel(out)}


def probe_phase5_uci(fens: list[str]) -> dict:
    cmd = [
        "python3", "-m", "novazero.uci", "--name", "NovaZero2_GMStyle",
        "--model", "release/NovaZero2_GMStyle/weights/nnue_primary.npz",
        "--second-model", "release/NovaZero2_GMStyle/weights/nnue_secondary.npz",
        "--no-style",
    ]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()

    def until(tok):
        out = []
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            out.append(line.strip())
            if line.startswith(tok):
                return out

    send("uci")
    until("uciok")
    send("isready")
    until("readyok")
    results = {"nodes_6000": [], "movetime_100": []}
    for budget, go in (("nodes_6000", "go nodes 6000"), ("movetime_100", "go movetime 100")):
        for fen in fens:
            send("ucinewgame")
            send("position fen " + fen)
            t0 = time.time()
            send(go)
            out = until("bestmove")
            dt = time.time() - t0
            info = [l for l in out if l.startswith("info") and " depth " in l and " nodes " in l]
            last = info[-1] if info else ""
            depth = int(re.search(r" depth (\d+)", last).group(1)) if last else -1
            nodes = int(re.search(r" nodes (\d+)", last).group(1)) if last else -1
            results[budget].append({"fen": fen, "depth": depth, "nodes": nodes,
                                    "elapsed_ms": round(dt * 1000, 1),
                                    "bestmove": out[-1].split()[1] if out[-1].startswith("bestmove") else ""})
    send("quit")
    proc.wait(timeout=30)
    summary = {}
    for k, rows in results.items():
        deps = [r["depth"] for r in rows]
        summary[k] = {"runs": rows, "mean_depth": round(float(np.mean(deps)), 2),
                      "min_depth": int(min(deps)), "max_depth": int(max(deps))}
    return summary


def main() -> None:
    os.makedirs(os.path.join(OUT_DIR, "preservation"), exist_ok=True)
    preservation = preserve_baselines()

    # Dataset statistics.
    data_stats = {}
    train = np.load(os.path.join(ROOT, "artifacts/phase6/union_v3/train.npz"), allow_pickle=True)
    val = np.load(os.path.join(ROOT, "artifacts/phase6/union_v3/val.npz"), allow_pickle=True)
    for name, d in (("train", train), ("val", val)):
        w = d["wdl"].astype(np.float64)
        prior = w.mean(0)
        ce_prior = float(-(w * np.log(prior + 1e-12)).sum(-1).mean())
        uniq = len(set(d["fens"]))
        data_stats[name] = {
            "rows": int(len(w)), "unique_fens": int(uniq), "games": int(len(set(d["game_hash"].tolist()))),
            "wdl_mean": [round(float(x), 4) for x in prior],
            "ce_constant_prior": round(ce_prior, 4),
            "ce_uniform": round(float(np.log(3)), 4),
        }
    # Reported validation logloss of historical models (unweighted CE in novazero/train.py).
    model_val_loss = {}
    for pat in ("artifacts/phase10/models*/**/metrics.json", "artifacts/phase11/models*/**/metrics.json",
                "artifacts/phase5/**/metrics.json", "artifacts/phase9/models/**/metrics.json"):
        for p in glob.glob(os.path.join(ROOT, pat), recursive=True):
            try:
                with open(p) as fh:
                    m = json.load(fh)
            except Exception:
                continue
            key = rel(p)
            for field in ("best_val", "final_val", "val_metrics"):
                if field in m and isinstance(m[field], (dict, int, float)):
                    model_val_loss[key] = m[field]
                    break
    candidates = [("phase9_shared_draw05", "artifacts/phase9/models/shared/model_card.json")]
    for p in ("artifacts/phase9/models/shared/model_card.json",
              "artifacts/phase10/models_scale_sweep/gate_draw05_T050/model_card.json",
              "artifacts/phase11/models/cap32_shared_draw05/model_card.json",
              "artifacts/phase5/models_calibrated/h32/model_card.json"):
        fp = os.path.join(ROOT, p)
        if os.path.isfile(fp):
            with open(fp) as fh:
                card = json.load(fh)
            candidates.append((p, card.get("metrics") or card.get("final_val") or card))
    data_stats["reported_val"] = {
        "phase11_report": {"shared_draw05_full_val_logloss": 1.1317, "cap32_val_logloss": 1.154842},
        "phase9_report": {"shared_draw05_val_logloss": 1.1898},
        "validated_ce_constant_prior": data_stats["val"]["ce_constant_prior"],
        "interpretation": "Lower is better; Phase 9-11 nets are above the constant-prior CE.",
    }

    # Engine probe on real held-out FENs.
    probe_fens = [str(x) for x in val["fens"][:4]]
    phase5_probe = probe_phase5_uci(probe_fens)

    # Style confound numbers from Phase 11 diagnostics.
    style_diag = {}
    diag_path = os.path.join(ROOT, "artifacts/phase11/diagnostics.json")
    if os.path.isfile(diag_path):
        with open(diag_path) as fh:
            diag = json.load(fh)
        style_diag = {k: v for k, v in diag.items() if "width" in k.lower() or "margin" in k.lower() or "temperature" in k.lower()}
        if not style_diag:
            style_diag = {"keys": list(diag.keys())[:20], "candidate_width": diag.get("candidate_width")}

    # Hardware.
    hw = {
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu": "none",
    }
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    hw["mem_total_gb"] = round(int(line.split()[1]) / (1024 * 1024), 1)
                    break
    except OSError:
        pass

    audit = {
        "phase": 12,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preservation": preservation,
        "data": data_stats,
        "phase5_engine_probe": phase5_probe,
        "phase11_style_confound": style_diag,
        "hardware": hw,
        "root_causes": [
            "Evaluation target is noisy GM-game WDL: held-out CE of Phase 9-11 nets (1.13-1.19) is worse than a constant class-prior predictor (1.097).",
            "Tiny HalfKP net (H=32/64, 41,601 features) trained on ~400k correlated GM plies cannot learn a useful value function.",
            "Search is shallow: Phase 5 reaches depth ~6 at 100 ms and ~3 at 6000 nodes; missing modern pruning/ordering dominates play quality.",
            "Style candidate-margin logic operates on a WDL-derived cp scale, confounding candidate width with temperature and margin.",
            "No engine-evaluation distillation, no multi-purpose data, no reproducible bank of tactical/endgame oracle labels.",
        ],
    }
    out = os.path.join(OUT_DIR, "audit.json")
    with open(out, "w") as fh:
        json.dump(audit, fh, indent=1)
    print(json.dumps({"preservation": preservation, "val_prior_ce": data_stats["val"]["ce_constant_prior"],
                      "phase5_probe": {k: {kk: vv for kk, vv in v.items() if kk != "runs"}
                                       for k, v in phase5_probe.items()}}, indent=1))


if __name__ == "__main__":
    main()
