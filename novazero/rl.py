"""Config-driven self-play reinforcement learning with supervised replay and gated promotion.

Usage: python -m novazero.rl --config configs/rl_smoke.yaml
The promotion gate reads the frozen val split; the test split is only reported, never used to pick.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from . import board as B
from .data import MAX_FEATURES, MAX_MOVES, load_split, sha256_file
from .encoding import legal_policy_map
from .features import extract_features, PAD_FEATURE
from .model import NovaNet, policy_loss, wdl_loss
from .selfplay import run_selfplay_cfg
from .train import evaluate_model, export_numpy, set_seed, to_tensors


def selfplay_samples_to_split(samples_path: str) -> dict:
    """Convert native self-play JSONL samples into the training split format."""
    feats_all, feat_len, wdl_all = [], [], []
    pol_idx_all, pol_prob_all, pol_len, fens = [], [], [], []
    skipped = {"feature_overflow": 0, "illegal_policy": 0}
    with open(samples_path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            fen = rec["fen"]
            bd = B.Board(fen)
            feats = extract_features(bd)
            if len(feats) > MAX_FEATURES:
                skipped["feature_overflow"] += 1
                continue
            pmap = legal_policy_map(bd)
            if not pmap:
                skipped["illegal_policy"] += 1
                continue
            visits = {}
            ok = True
            for pi, p in rec["policy"]:
                pi = int(pi)
                if pi not in pmap:
                    ok = False
                    break
                visits[pi] = visits.get(pi, 0.0) + float(p)
            if not ok or not visits:
                skipped["illegal_policy"] += 1
                continue
            idxs = sorted(pmap.keys())
            probs = [max(visits.get(i, 0.0), 0.0) for i in idxs]
            total = sum(probs)
            if total <= 0:
                skipped["illegal_policy"] += 1
                continue
            probs = [p / total for p in probs]
            r = float(rec["result"])  # white points: 1.0 win, 0.5 draw, 0.0 loss
            if abs(r - 0.5) <= 1e-6:
                white_win, draw, black_win = 0.0, 1.0, 0.0
            elif r > 0.5:
                white_win, draw, black_win = 1.0, 0.0, 0.0
            else:
                white_win, draw, black_win = 0.0, 0.0, 1.0
            if bd.turn == B.WHITE:
                wdl = [white_win, draw, black_win]
            else:
                wdl = [black_win, draw, white_win]
            fens.append(fen)
            feat_len.append(len(feats))
            feats_all.append(feats + [PAD_FEATURE] * (MAX_FEATURES - len(feats)))
            wdl_all.append(wdl)
            pol_len.append(len(idxs))
            pol_idx_all.append(idxs + [0] * (MAX_MOVES - len(idxs)))
            pol_prob_all.append(probs + [0.0] * (MAX_MOVES - len(idxs)))
    n = len(fens)
    return {
        "features": np.array(feats_all, dtype=np.uint16).reshape(n, MAX_FEATURES),
        "feat_len": np.array(feat_len, dtype=np.uint8),
        "wdl": np.array(wdl_all, dtype=np.float32).reshape(n, 3),
        "pol_idx": np.array(pol_idx_all, dtype=np.uint16).reshape(n, MAX_MOVES),
        "pol_prob": np.array(pol_prob_all, dtype=np.float32).reshape(n, MAX_MOVES),
        "pol_len": np.array(pol_len, dtype=np.uint16),
        "fens": np.array(fens),
        "skipped": skipped,
    }


def _batch_from(data: dict, idx: torch.Tensor, device: str) -> dict:
    return {
        "features": data["features"][idx].to(device),
        "wdl": data["wdl"][idx].to(device),
        "pol_idx": data["pol_idx"][idx].to(device),
        "pol_prob": data["pol_prob"][idx].to(device),
        "pol_len": data["pol_len"][idx].to(device),
    }


def _eval_gate(val_metrics: dict, policy_weight: float) -> float:
    return val_metrics["wdl_logloss"] + policy_weight * val_metrics["policy_ce"]


def run_rl(cfg: dict) -> dict:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    device = cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    rc = cfg["rl"]
    out_dir = rc["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # 1. self-play generation with the starting evaluator
    sp_cfg = cfg["selfplay"]
    sp_meta = run_selfplay_cfg(sp_cfg)
    samples_path = sp_meta["samples_path"]
    rl_split = selfplay_samples_to_split(samples_path)
    n_rl = int(rl_split["features"].shape[0])
    if n_rl == 0:
        raise RuntimeError("no usable self-play samples")
    rl_data = to_tensors(rl_split)

    # 2. supervised replay buffer from the training split only (val/test never enter training)
    data_dir = cfg["data"]["dir"]
    replay_npz = load_split(data_dir, "train")
    max_replay = int(cfg["data"].get("max_replay", 0))
    if max_replay > 0 and max_replay < replay_npz["features"].shape[0]:
        rng0 = np.random.default_rng(seed)
        keep = np.sort(rng0.choice(replay_npz["features"].shape[0], max_replay, replace=False))
        replay_npz = {k: v[keep] for k, v in replay_npz.items()}
    replay_data = to_tensors(replay_npz)
    n_replay = int(replay_data["features"].shape[0])

    val_npz = load_split(data_dir, "val")
    test_npz = load_split(data_dir, "test")
    val_data = to_tensors(val_npz)
    test_data = to_tensors(test_npz)

    # 3. model
    model_pt = cfg["model_pt"]
    ckpt = torch.load(model_pt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    H = int(sd["emb.weight"].shape[1])
    H2 = int(sd["fc1.weight"].shape[0])
    model = NovaNet(hidden=H, hidden2=H2).to(device)
    model.load_state_dict(sd)

    batch = int(rc.get("batch_size", 128))
    steps = int(rc.get("steps", 100))
    lr = float(rc.get("lr", 1e-3))
    wd = float(rc.get("weight_decay", 0.0))
    w_wdl = float(rc.get("wdl_weight", 1.0))
    w_pol = float(rc.get("policy_weight", 1.0))
    grad_clip = float(rc.get("grad_clip", 1.0))
    eval_every = int(rc.get("eval_every", max(1, steps)))
    replay_frac = float(cfg["data"].get("replay_fraction", 0.5))
    n_rep_batch = int(round(batch * replay_frac))
    if n_rep_batch > n_replay:
        n_rep_batch = n_replay
    n_rl_batch = batch - n_rep_batch
    if n_rl_batch <= 0:
        n_rl_batch = 1

    base_val = evaluate_model(model, val_data, device)
    base_test = evaluate_model(model, test_data, device)
    base_gate = _eval_gate(base_val, w_pol)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * min(s / max(1, steps), 1.0)))
    )
    metrics_path = os.path.join(out_dir, "train_log.jsonl")
    open(metrics_path, "w").close()
    g = torch.Generator().manual_seed(seed)
    rep_perm = torch.randperm(n_replay, generator=g)
    rep_pos = 0
    best_gate = base_gate
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val = base_val
    best_step = 0
    t0 = time.time()
    history = []
    model.train()
    for step in range(steps):
        if n_rep_batch > 0:
            if rep_pos + n_rep_batch > n_replay:
                rep_perm = torch.randperm(n_replay, generator=g)
                rep_pos = 0
            rep_idx = rep_perm[rep_pos:rep_pos + n_rep_batch]
            rep_pos += n_rep_batch
        else:
            rep_idx = torch.empty(0, dtype=torch.long)
        rl_idx = torch.randint(0, n_rl, (n_rl_batch,), generator=g)
        rb = _batch_from(replay_data, rep_idx, device)
        sb = _batch_from(rl_data, rl_idx, device)
        f = torch.cat([rb["features"], sb["features"]], 0)
        w = torch.cat([rb["wdl"], sb["wdl"]], 0)
        pi = torch.cat([rb["pol_idx"], sb["pol_idx"]], 0)
        pp = torch.cat([rb["pol_prob"], sb["pol_prob"]], 0)
        pl = torch.cat([rb["pol_len"], sb["pol_len"]], 0)
        optimizer.zero_grad(set_to_none=True)
        wl, plog = model.forward_features(f)
        l_wdl = wdl_loss(wl, w)
        l_pol = policy_loss(plog, pi, pp, pl)
        loss = w_wdl * l_wdl + w_pol * l_pol
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        if (step + 1) % eval_every == 0 or step == steps - 1:
            val_m = evaluate_model(model, val_data, device)
            gate = _eval_gate(val_m, w_pol)
            rec = {"step": step + 1, "loss": float(loss.detach()), "wdl_ce": float(l_wdl.detach()),
                   "policy_ce": float(l_pol.detach()), "lr": optimizer.param_groups[0]["lr"],
                   "val": val_m, "gate": gate, "elapsed": round(time.time() - t0, 2)}
            history.append(rec)
            with open(metrics_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if gate < best_gate:
                best_gate = gate
                best_val = val_m
                best_step = step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    final_val = evaluate_model(model, val_data, device)
    final_test = evaluate_model(model, test_data, device)
    promoted = bool(best_gate < base_gate - 1e-9)
    promoted_dir = os.path.join(out_dir, "promoted")
    os.makedirs(promoted_dir, exist_ok=True)
    # the run's best state is always saved; `promoted` records whether it passed the gate.
    model_path = os.path.join(promoted_dir, "model.pt")
    torch.save({"model": model.state_dict(), "config": cfg, "promoted": promoted,
                "base_gate": base_gate, "best_gate": best_gate, "best_step": best_step,
                "base_val": base_val, "best_val": best_val}, model_path)
    export_path = os.path.join(promoted_dir, "model_export.npz")
    export_numpy(model, export_path)

    summary = {
        "config": cfg,
        "seed": seed,
        "device": device,
        "selfplay": {k: sp_meta[k] for k in
                     ("samples", "games", "results", "mean_plies", "elapsed_sec", "samples_path")},
        "selfplay_samples_sha256": sp_meta["samples_sha256"],
        "selfplay_model_sha256": sp_meta["model_sha256"],
        "rl_rows": n_rl,
        "rl_skipped": rl_split["skipped"],
        "replay_rows": n_replay,
        "replay_fraction": replay_frac,
        "gate": {"metric": "val wdl_logloss + policy_weight * val policy_ce",
                 "base_val": base_val, "base_gate": base_gate,
                 "best_val": best_val, "best_gate": best_gate, "best_step": best_step,
                 "improvement": base_gate - best_gate},
        "promoted": promoted,
        "base_test": base_test,
        "final_val": final_val,
        "final_test": final_test,
        "steps": steps,
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
        "model_path": model_path,
        "export_path": export_path,
        "model_sha256": sha256_file(model_path),
        "export_sha256": sha256_file(export_path),
        "train_log": metrics_path,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    summary = run_rl(cfg)
    print(json.dumps({k: summary[k] for k in
                      ("promoted", "gate", "base_test", "final_test", "rl_rows", "elapsed_sec",
                       "export_path")}, indent=1))


if __name__ == "__main__":
    main()
