"""Config-driven MCTS/PUCT self-play generation with the native NNUE evaluator.

Usage: python -m novazero.selfplay --config configs/selfplay_smoke.yaml
Writes <out_dir>/samples.jsonl (one position sample per line) and <out_dir>/selfplay.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import yaml

from . import native as N


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_selfplay_cfg(cfg: dict) -> dict:
    model_path = cfg["model"]
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    shapes = N.load_model(model_path)
    samples_path = os.path.join(out_dir, "samples.jsonl")
    t0 = time.time()
    total = N.selfplay(
        samples_path,
        num_games=int(cfg.get("games", 4)),
        sims=int(cfg.get("sims", 32)),
        cpuct=float(cfg.get("cpuct", 1.5)),
        dirichlet_alpha=float(cfg.get("dirichlet_alpha", 0.3)),
        dirichlet_eps=float(cfg.get("dirichlet_eps", 0.25)),
        temp_moves=int(cfg.get("temp_moves", 6)),
        temperature=float(cfg.get("temperature", 1.0)),
        max_plies=int(cfg.get("max_plies", 80)),
        seed=int(cfg.get("seed", 1)),
        threads=int(cfg.get("threads", 1)),
        start_fen=cfg.get("start_fen", ""),
    )
    elapsed = time.time() - t0
    games = {}
    n_lines = 0
    with open(samples_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            n_lines += 1
            g = rec["game"]
            if g not in games:
                games[g] = {"result": rec["result"], "plies": 0}
            games[g]["plies"] += 1
    results = {"white_win": 0, "draw": 0, "black_win": 0}
    for g in games.values():
        if g["result"] > 0.75:
            results["white_win"] += 1
        elif g["result"] < 0.25:
            results["black_win"] += 1
        else:
            results["draw"] += 1
    meta = {
        "config": cfg,
        "model_sha256": sha256_file(model_path),
        "model_shapes": shapes,
        "samples": n_lines,
        "games": len(games),
        "results": results,
        "mean_plies": (sum(g["plies"] for g in games.values()) / len(games)) if games else 0.0,
        "elapsed_sec": elapsed,
        "samples_per_sec": n_lines / elapsed if elapsed > 0 else 0.0,
        "samples_path": samples_path,
        "samples_sha256": sha256_file(samples_path),
    }
    assert n_lines == total, (n_lines, total)
    with open(os.path.join(out_dir, "selfplay.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    meta = run_selfplay_cfg(cfg)
    print(json.dumps({k: meta[k] for k in
                      ("samples", "games", "results", "mean_plies", "elapsed_sec",
                       "samples_per_sec", "samples_path")}, indent=1))


if __name__ == "__main__":
    main()
