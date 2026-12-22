"""Config-driven training entry point.

Usage: python -m novazero.train --config configs/smoke.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import yaml

from .data import ensure_prepared, load_split, sha256_file
from .encoding import NUM_POLICY
from .features import NUM_FEATURES_PADDED
from .model import NovaNet, masked_policy_logits, policy_loss, wdl_loss


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensors(split: dict) -> dict:
    out = {
        "features": torch.from_numpy(split["features"].astype(np.int64)),
        "wdl": torch.from_numpy(split["wdl"].astype(np.float32)),
        "pol_idx": torch.from_numpy(split["pol_idx"].astype(np.int64)),
        "pol_prob": torch.from_numpy(split["pol_prob"].astype(np.float32)),
        "pol_len": torch.from_numpy(split["pol_len"].astype(np.int64)),
    }
    if "domain_id" in split:
        out["domain_id"] = torch.from_numpy(split["domain_id"].astype(np.int64))
    return out


def evaluate_model(model, data: dict, device: str, batch: int = 512,
                   expert=None, gate=None) -> dict:
    model.eval()
    n = data["features"].shape[0]
    wdl_ce = brier = 0.0
    correct = 0
    pol_ce = 0.0
    top1 = 0
    top3 = 0
    with torch.no_grad():
        for i in range(0, n, batch):
            f = data["features"][i:i + batch].to(device)
            w = data["wdl"][i:i + batch].to(device)
            pi = data["pol_idx"][i:i + batch].to(device)
            pp = data["pol_prob"][i:i + batch].to(device)
            pl = data["pol_len"][i:i + batch].to(device)
            e = expert[i:i + batch].to(device) if expert is not None else None
            g = gate[i:i + batch].to(device) if gate is not None else None
            wl, plog = model.forward_features(f, expert_id=e, gate_value=g)
            logp = torch.log_softmax(wl, -1)
            wdl_ce += float(-(w * logp).sum(-1).sum())
            pw = torch.softmax(wl, -1)
            brier += float(((pw - w) ** 2).sum(-1).sum())
            correct += int((wl.argmax(-1) == w.argmax(-1)).sum())
            B, M = pi.shape
            masked, safe, valid = masked_policy_logits(plog, pi, pl)
            lp = torch.log_softmax(masked, -1).gather(1, safe)
            pol_ce += float(-(pp * lp * valid).sum(-1).sum())
            legal_logits = torch.where(valid, plog.gather(1, safe), torch.full_like(plog[:, :1], -1e9))
            tgt = pp.argmax(1)
            rank = (legal_logits > legal_logits.gather(1, tgt.unsqueeze(1))).sum(1)
            top1 += int((rank == 0).sum())
            top3 += int((rank < 3).sum())
    model.train()
    return {
        "n": n,
        "wdl_logloss": wdl_ce / n,
        "wdl_brier": brier / n,
        "wdl_accuracy": correct / n,
        "policy_ce": pol_ce / n,
        "policy_top1": top1 / n,
        "policy_top3": top3 / n,
    }


def export_numpy(model: NovaNet, path: str):
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    base = {
        "emb": sd["emb.weight"],
        "b0": sd["b0"],
        "w1": sd["fc1.weight"].T.copy(),
        "b1": sd["fc1.bias"],
        "w_pol": sd["pol.weight"].T.copy(),
        "b_pol": sd["pol.bias"],
    }
    if model.wdl_experts == 1:
        base["w_wdl"] = sd["wdl.weight"].T.copy()
        base["b_wdl"] = sd["wdl.bias"]
    else:
        for e in range(model.wdl_experts):
            base[f"w_wdl_{e}"] = sd[f"wdl.{e}.weight"].T.copy()
            base[f"b_wdl_{e}"] = sd[f"wdl.{e}.bias"]
    if model.gate_hidden > 0:
        base["w_gate_0"] = sd["gate.0.weight"].copy()
        base["b_gate_0"] = sd["gate.0.bias"]
        base["w_gate_2"] = sd["gate.2.weight"].copy()
        base["b_gate_2"] = sd["gate.2.bias"]
    np.savez(path, **base)


def build_data_card(manifest: dict, data_dir: str) -> dict:
    cfg = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), dict) else {}
    dataset_id = (cfg.get("dataset_id") or dataset.get("id") or manifest.get("dataset_id")
                  or manifest.get("revision", "unknown"))
    revision = manifest.get("revision") or cfg.get("revision") or dataset.get("revision", "unknown")
    source_sha: dict[str, str] = {}
    if isinstance(dataset.get("sources"), list):
        source_sha = {s["source"]: s["sha256"] for s in dataset["sources"] if isinstance(s, dict)}
    elif isinstance(manifest.get("sources"), dict):
        source_sha = {
            s.get("file") or s.get("source") or s.get("path"): s.get("sha256")
            for s in manifest["sources"].get("files", [])
            if isinstance(s, dict)
        }
    card = {
        "dataset": dataset_id,
        "revision": revision,
        "data_manifest_sha256": sha256_file(os.path.join(data_dir, "manifest.json")),
        "source_sha256": source_sha,
        "splits": manifest.get("splits", {}),
    }
    if "parquet_sha256" in manifest:
        card["parquet_sha256"] = manifest["parquet_sha256"]
    if "counts" in manifest:
        card["counts"] = manifest["counts"]
    for key in ("v4_manifest_sha256", "gm_manifest_sha256", "v4_dir", "gm_dir"):
        if key in manifest:
            card[key] = manifest[key]
    return card


def train(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    out_dir = cfg["train"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    data_dir = cfg["data"].get("prepared_dir") or cfg["data"]["out_dir"]
    if cfg["data"].get("prepared"):
        with open(os.path.join(data_dir, "manifest.json")) as f:
            manifest = json.load(f)
    else:
        manifest = ensure_prepared(cfg)
    train_npz = load_split(data_dir, "train")
    val_npz = load_split(data_dir, "val")
    train_data = to_tensors(train_npz)
    val_data = to_tensors(val_npz)
    train_fens = train_npz.get("fens")
    val_fens = val_npz.get("fens")
    del train_npz, val_npz

    if cfg.get("num_threads"):
        torch.set_num_threads(int(cfg["num_threads"]))
    device = cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    mc = cfg["model"]
    model = NovaNet(hidden=int(mc.get("H", 64)), hidden2=int(mc.get("H2", 64)),
                    sparse_grad=bool(mc.get("sparse_grad", False)),
                    wdl_experts=int(mc.get("wdl_experts", 1)),
                    gate_hidden=int(mc.get("gate_hidden", 0)),
                    init_scale=float(mc.get("init_scale", 0.01)),
                    bias_init=float(mc.get("bias_init", 0.0)),
                    num_features=int(mc.get("features", NUM_FEATURES_PADDED))).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    tc = cfg["train"]
    batch = int(tc.get("batch_size", 128))
    # Conditioning inputs for expert/gated heads: hard expert ids per row plus a
    # normalized gate value in [-1, 1] from material points.
    cond_expert = None
    cond_gate = None
    if model.wdl_experts > 1 or model.gate_hidden > 0:
        from . import phase_signal
        if train_fens is None or val_fens is None:
            raise ValueError("phase-conditioned model requires fens in the train/val splits")
        mats = phase_signal.material_array(train_fens)
        if model.wdl_experts > 1:
            cond_expert = torch.from_numpy(
                phase_signal.expert_array(mats, model.wdl_experts))
        cond_gate = torch.from_numpy(
            2.0 * mats.astype(np.float32) / phase_signal.MAX_MATERIAL - 1.0)
        val_mats = phase_signal.material_array(val_fens)
        if model.wdl_experts > 1:
            val_expert = phase_signal.expert_array(val_mats, model.wdl_experts)
        val_gate = 2.0 * val_mats.astype(np.float32) / phase_signal.MAX_MATERIAL - 1.0
        if cond_expert is not None:
            cond_expert = cond_expert.to(device)
            val_expert_t = torch.from_numpy(val_expert).to(device)
        else:
            val_expert_t = None
        if cond_gate is not None:
            cond_gate = cond_gate.to(device)
            val_gate_t = torch.from_numpy(val_gate).to(device)
        else:
            val_gate_t = None
    else:
        val_expert_t = None
        val_gate_t = None
    batch = int(tc.get("batch_size", 128))
    epochs = int(tc.get("epochs", 1))
    lr = float(tc.get("lr", 1e-3))
    wd = float(tc.get("weight_decay", 0.0))
    w_wdl = float(tc.get("wdl_weight", 1.0))
    w_pol = float(tc.get("policy_weight", 1.0)) if tc.get("train_policy", True) else 0.0
    grad_clip = float(tc.get("grad_clip", 1.0))
    amp = bool(tc.get("amp", False)) and device == "cuda"
    max_steps = int(tc.get("max_steps", 0))
    log_every = int(tc.get("log_every", 1))
    ckpt_every = int(tc.get("checkpoint_every", 0))
    select_metric = str(tc.get("select_metric", "joint"))
    wdl_cw = tc.get("wdl_class_weights")
    class_weight = None
    if wdl_cw is not None:
        n_wdl = int(train_data["wdl"].shape[-1])
        if len(wdl_cw) != n_wdl:
            raise ValueError(f"wdl_class_weights must have {n_wdl} entries matching the WDL target classes")
        class_weight = torch.tensor([float(x) for x in wdl_cw], dtype=torch.float32, device=device)
    domain_table = None
    dw_cfg = tc.get("domain_weights")
    if dw_cfg is not None:
        if "domain_id" not in train_data:
            raise ValueError("domain_weights requires domain_id in the training split")
        domain_table = torch.ones(int(train_data["domain_id"].max().item()) + 1, dtype=torch.float32, device=device)
        for k, v in dw_cfg.items():
            if int(k) >= len(domain_table):
                raise ValueError(f"domain_weights key {k} out of range")
            domain_table[int(k)] = float(v)

    if bool(mc.get("sparse_grad", False)):
        optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_train = train_data["features"].shape[0]
    steps_per_epoch = max(1, (n_train + batch - 1) // batch)
    total_steps = steps_per_epoch * epochs
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    warmup = max(1, int(total_steps * float(tc.get("warmup_frac", 0.1))))

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(prog, 1.0))))

    resume_from = tc.get("resume_from")
    step = 0
    start_epoch = 0
    start_offset = 0
    best_val = None
    best_state = None
    resumed_path = None
    if resume_from:
        if isinstance(resume_from, bool) or str(resume_from).lower() in ("auto", "true"):
            resumed_path = os.path.join(out_dir, "checkpoint_step.pt")
        else:
            resumed_path = str(resume_from)
        ckpt = torch.load(resumed_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "next_step" in ckpt:
            step = int(ckpt["next_step"])
            start_epoch = int(ckpt.get("epoch", 0))
            start_offset = int(ckpt.get("offset", 0))
        else:
            step = int(ckpt.get("step", 0)) + 1
        best_val = ckpt.get("best_val")
        best_state = ckpt.get("best_state")

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    if resumed_path:
        open(metrics_path, "a").close()
    else:
        open(metrics_path, "w").close()
    t0 = time.time()
    log_history = []
    model.train()
    stop = False
    for epoch in range(start_epoch, epochs):
        g = torch.Generator().manual_seed(seed + epoch)
        perm = torch.randperm(n_train, generator=g)
        first = start_offset if epoch == start_epoch else 0
        for i in range(first, n_train, batch):
            if step >= total_steps:
                stop = True
                break
            idx = perm[i:i + batch]
            f = train_data["features"][idx].to(device)
            w = train_data["wdl"][idx].to(device)
            pi = train_data["pol_idx"][idx].to(device)
            pp = train_data["pol_prob"][idx].to(device)
            pl = train_data["pol_len"][idx].to(device)
            cur_lr = lr_at(step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                if cond_expert is not None or cond_gate is not None:
                    e = cond_expert[idx] if cond_expert is not None else None
                    g = cond_gate[idx] if cond_gate is not None else None
                    wl, plog = model.forward_features(f, expert_id=e, gate_value=g)
                else:
                    wl, plog = model.forward_features(f)
                sw = None
                if class_weight is not None:
                    sw = (w * class_weight).sum(-1)
                if domain_table is not None:
                    dw = domain_table[train_data["domain_id"][idx].to(device)]
                    sw = dw if sw is None else sw * dw
                l_wdl = wdl_loss(wl.float(), w, sample_weight=sw)
                l_pol = policy_loss(plog.float(), pi, pp, pl) if w_pol > 0 else torch.tensor(0.0)
                loss = w_wdl * l_wdl + w_pol * l_pol
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if step % log_every == 0:
                rec = {"step": step, "epoch": epoch, "loss": float(loss.detach()), "wdl_ce": float(l_wdl.detach()),
                       "policy_ce": float(l_pol.detach()), "lr": cur_lr, "elapsed": round(time.time() - t0, 3)}
                log_history.append(rec)
                with open(metrics_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            if ckpt_every > 0 and (step + 1) % ckpt_every == 0:
                ckpt_tmp = os.path.join(out_dir, "checkpoint_step.pt.tmp")
                torch.save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "next_step": step + 1,
                    "epoch": epoch,
                    "offset": i + batch,
                    "best_val": best_val,
                    "best_state": best_state,
                    "config": cfg,
                }, ckpt_tmp)
                os.replace(ckpt_tmp, os.path.join(out_dir, "checkpoint_step.pt"))
            step += 1
        val_metrics = evaluate_model(model, val_data, device,
                                     expert=val_expert_t, gate=val_gate_t)
        rec = {"step": step, "epoch": epoch, "val": val_metrics, "elapsed": round(time.time() - t0, 3)}
        log_history.append(rec)
        with open(metrics_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if select_metric == "wdl":
            key = val_metrics["wdl_logloss"]
        elif select_metric == "policy":
            key = val_metrics["policy_ce"]
        elif select_metric == "joint":
            key = val_metrics["wdl_logloss"] + (w_pol * val_metrics["policy_ce"] if w_pol > 0 else 0.0)
        else:
            raise ValueError(f"unknown select_metric: {select_metric}")
        if best_val is None or key < best_val["key"]:
            best_val = {"key": key, "metrics": val_metrics, "epoch": epoch, "step": step}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt_path = os.path.join(out_dir, "model.pt")
    torch.save({"model": model.state_dict(), "config": cfg, "best_val": best_val}, ckpt_path)
    export_path = os.path.join(out_dir, "model_export.npz")
    export_numpy(model, export_path)
    final_val = evaluate_model(model, val_data, device,
                               expert=val_expert_t, gate=val_gate_t)

    summary = {
        "config_path": config_path,
        "config": cfg,
        "seed": seed,
        "device": device,
        "resumed_from": resumed_path,
        "amp_requested": bool(tc.get("amp", False)),
        "amp_active": amp,
        "torch_version": torch.__version__,
        "params": n_params,
        "steps": step,
        "epochs": epochs,
        "train_rows": n_train,
        "val_rows": int(val_data["features"].shape[0]),
        "elapsed_sec": round(time.time() - t0, 2),
        "best_val": best_val,
        "final_val": final_val,
        "data_manifest": manifest,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "export_sha256": sha256_file(export_path),
        "export_path": export_path,
        "metrics_jsonl": metrics_path,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=1)
    data_card = build_data_card(manifest, data_dir)
    with open(os.path.join(out_dir, "model_card.json"), "w") as f:
        json.dump({
            "name": "NovaZero NNUE-style evaluator (Phase 1)",
            "architecture": {"type": "half-king sparse EmbeddingBag + MLP",
                             "features": model.num_features - 1, "hidden": int(mc.get("H", 64)),
                             "hidden2": int(mc.get("H2", 64)), "heads": {"wdl": 3, "policy": NUM_POLICY}},
            "data": data_card,
            "training": {"seed": seed, "steps": step, "best_val": best_val, "final_val": final_val},
            "weights_sha256": sha256_file(export_path),
            "usage": "numpy inference via novazero.model_eval.ModelEvaluator; not a human-move model",
        }, f, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    summary = train(args.config)
    print(json.dumps({k: summary[k] for k in ("device", "amp_active", "params", "steps", "train_rows",
                                              "val_rows", "elapsed_sec", "final_val", "export_path")}, indent=1))


if __name__ == "__main__":
    main()
