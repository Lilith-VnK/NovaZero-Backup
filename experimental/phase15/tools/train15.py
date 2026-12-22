"""NovaZero Phase 15: config-driven NNUE trainer (NZ15NNU1 export).

Extends the Phase 14 hybrid trainer with:
  - shared-perspective feature layouts (864 inputs, optional horizontal mirror)
  - selectable activations (relu / crelu / screlu) on both hidden layers
  - optional phase re-weighting and longer cosine schedules
  - resumable checkpoints (checkpoint_last.pt) and deterministic seeds

Usage:
  python3 -m experimental.phase15.tools.train15 --config configs/phase15_h128_legacy_long.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from experimental.phase15.tools import features15 as F15

ROOT = Path(__file__).resolve().parents[3]
ACT_IDS = {"relu": 0, "crelu": 1, "screlu": 2}


def in_size_for(layout: str) -> int:
    return F15.SHARED_IN if layout in ("shared", "shared_mirror") else F15.LEGACY_IN


def apply_act(z: torch.Tensor, act: str) -> torch.Tensor:
    if act == "crelu":
        return z.clamp(0.0, 1.0)
    if act == "screlu":
        c = z.clamp(0.0, 1.0)
        return c * c
    return F.relu(z)


class Nnue15(nn.Module):
    def __init__(self, in_size: int, hidden: int = 128, hidden2: int = 32, act: str = "relu",
                 use_wdl: bool = False):
        super().__init__()
        self.in_size = in_size
        self.pad = in_size
        self.hidden = hidden
        self.hidden2 = hidden2
        self.act = act
        self.emb = nn.EmbeddingBag(in_size + 1, hidden, mode="sum")
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        with torch.no_grad():
            self.emb.weight[self.pad].zero_()
        self.b0 = nn.Parameter(torch.zeros(hidden))
        self.fc1 = nn.Linear(hidden, hidden2)
        self.fc2 = nn.Linear(hidden2, 1)
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.fc2.weight, 0.0, 0.05)
        self.use_wdl = use_wdl
        self.wdl_head = nn.Linear(hidden2, 3) if use_wdl else None

    def forward(self, x):
        z = self.emb(x) + self.b0
        h = apply_act(z, self.act)
        h2 = apply_act(self.fc1(h), self.act)
        cp = self.fc2(h2).squeeze(-1)
        if self.wdl_head is not None:
            return cp, self.wdl_head(h2)
        return cp


def predict_torch(model: nn.Module, x: np.ndarray, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = np.empty(len(x), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.from_numpy(np.asarray(x[s:s + batch]).astype(np.int64))
            out[s:s + batch] = model(xb).numpy()
    return out


def pred_metrics(pred_cp, cp, phase=None):
    err = pred_cp.astype(np.float64) - cp.astype(np.float64)
    r = {"n": int(len(cp)), "mae_cp": round(float(np.abs(err).mean()), 2),
         "rmse_cp": round(float(np.sqrt((err ** 2).mean())), 2),
         "bias_cp": round(float(err.mean()), 2),
         "pearson": round(float(np.corrcoef(pred_cp, cp)[0, 1]), 4),
         "sign_accuracy": round(float(((pred_cp > 0) == (cp > 0)).mean()), 4)}
    if phase is not None:
        r["phases"] = {}
        for ph, nm in ((0, "opening"), (1, "middlegame"), (2, "endgame")):
            m = phase == ph
            if m.sum():
                e = err[m]
                r["phases"][nm] = {"n": int(m.sum()), "mae_cp": round(float(np.abs(e).mean()), 2),
                                   "pearson": round(float(np.corrcoef(pred_cp[m], cp[m])[0, 1]), 4)}
    return r


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_nnue15(model: Nnue15, path: Path, out_scale: float, layout: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"NZ15NNU1")
        f.write(struct.pack("<4i", 1, model.in_size, model.hidden, model.hidden2))
        f.write(struct.pack("<f", out_scale))
        f.write(struct.pack("<2i", ACT_IDS[model.act], F15.LAYOUT_IDS[layout]))
        emb = model.emb.weight.detach().numpy()[: model.in_size].astype("<f4")
        b0 = model.b0.detach().numpy().astype("<f4")
        w1 = model.fc1.weight.detach().numpy().astype("<f4")
        b1 = model.fc1.bias.detach().numpy().astype("<f4")
        w2 = model.fc2.weight.detach().numpy().reshape(-1).astype("<f4")
        b2 = model.fc2.bias.detach().numpy().astype("<f4")
        for arr in (emb, b0, w1, b1, w2, b2):
            arr.tofile(f)


def load_dataset(path: Path, layout: str, cp_key: str, wdl_key, clip: int, tag: str, max_rows: int = 0):
    d = np.load(path, allow_pickle=True)
    n = len(d["fens"])
    idx = np.arange(min(n, max_rows)) if (max_rows and max_rows < n) else np.arange(n)
    fens = d["fens"][idx]
    cp = np.clip(d[cp_key][idx].astype(np.float32), -clip, clip) if clip else d[cp_key][idx].astype(np.float32)
    wdl = d[wdl_key][idx].astype(np.float32) if (wdl_key and wdl_key in d.files) else None
    phase = d["phase"][idx] if "phase" in d.files else None
    if layout in ("shared", "shared_mirror"):
        a, b = F15.load_shared_features(d["fens"], tag, path)
        x = a[idx] if layout == "shared" else b[idx]
    else:
        x = F15.load_legacy_features(d["fens"], tag, path)[idx]
    if max_rows:
        x = x[: len(idx)]
    return x, cp, wdl, phase, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    mcfg, dcfg, tcfg = cfg["model"], cfg["data"], cfg["train"]
    name = args.name or mcfg["name"]
    layout = mcfg.get("layout", "legacy")
    act = mcfg.get("act", "relu")
    hidden = int(mcfg.get("hidden", 128))
    hidden2 = int(mcfg.get("hidden2", 32))
    scale = float(mcfg.get("scale", 100.0))
    epochs = int(args.epochs or tcfg.get("epochs", 12))
    batch = int(tcfg.get("batch", 4096))
    lr = float(tcfg.get("lr", 0.002))
    lr_min = float(tcfg.get("lr_min", 1e-4))
    wd = float(tcfg.get("weight_decay", 1e-5))
    seed = int(tcfg.get("seed", 15))
    huber_beta = float(tcfg.get("huber_beta", 2.0))
    wdl_weight = float(tcfg.get("wdl_weight", 0.0))
    phase_w = tcfg.get("phase_weights") or [1.0, 1.0, 1.0]
    clip = int(dcfg.get("clip_cp", 2000))
    threads = int(tcfg.get("threads", 2))
    warmup = int(tcfg.get("warmup_epochs", 0))
    out_dir = ROOT / cfg.get("out_dir", f"artifacts/phase15/models/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)

    in_size = in_size_for(layout)
    model = Nnue15(in_size, hidden, hidden2, act=act, use_wdl=wdl_weight > 0)
    t0 = time.time()
    tr_path = ROOT / dcfg["train"]
    x_tr, y_tr, wdl_tr, ph_tr, tr_n = load_dataset(
        tr_path, layout, dcfg.get("train_cp_key", "cp"), dcfg.get("train_wdl_key"),
        clip, "train", int(args.max_rows or dcfg.get("max_rows", 0)))
    va_path = ROOT / dcfg["val"]
    x_va, y_va, wdl_va, ph_va, _ = load_dataset(
        va_path, layout, dcfg.get("val_cp_key", "cp"), dcfg.get("val_wdl_key"), clip, "val")
    print(f"[{name}] layout={layout} act={act} in={in_size} H={hidden} H2={hidden2} "
          f"train={len(x_tr)} val={len(x_va)} wdl_weight={wdl_weight} "
          f"phase_weights={phase_w} feat_s={time.time() - t0:.1f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr_min)
    if args.resume and (out_dir / "checkpoint_last.pt").exists():
        model.load_state_dict(torch.load(out_dir / "checkpoint_last.pt", weights_only=True))
    y_tr_t = y_tr / 100.0
    if wdl_weight > 0 and wdl_tr is None:
        raise ValueError("wdl_weight > 0 requires train_wdl_key in training data")
    pw = np.array(phase_w, dtype=np.float32)
    w_all = pw[ph_tr.astype(np.int64)] if ph_tr is not None else None
    if w_all is not None:
        w_all = w_all / w_all.mean()
    log_path = out_dir / "metrics.jsonl"
    mode = "a" if args.resume else "w"
    logf = open(log_path, mode)
    best = (float("inf"), 0, None, None)
    valid_ys = np.clip(y_va, -2000, 2000)
    n_tr = len(x_tr)
    for ep in range(1, epochs + 1):
        if warmup > 0 and ep <= warmup:
            for g in opt.param_groups:
                g["lr"] = lr * ep / max(warmup, 1)
        model.train()
        perm = np.random.permutation(n_tr)
        tot, tot_cp, tot_wdl, nb = 0.0, 0.0, 0.0, 0
        for s in range(0, n_tr, batch):
            rows = perm[s:s + batch]
            xb = torch.from_numpy(np.asarray(x_tr[rows]).astype(np.int64))
            yb = torch.from_numpy(y_tr_t[rows])
            out = model(xb)
            if isinstance(out, tuple):
                cp_pred, wdl_logits = out
                yw = torch.from_numpy(wdl_tr[rows] / 1000.0)
                loss_cp = F.smooth_l1_loss(cp_pred, yb, beta=huber_beta)
                loss_wdl = -(yw * F.log_softmax(wdl_logits, dim=-1)).sum(dim=-1).mean()
                loss = loss_cp + wdl_weight * loss_wdl
                tot_cp += float(loss_cp.item())
                tot_wdl += float(loss_wdl.item())
            else:
                if w_all is not None:
                    sw = torch.from_numpy(w_all[rows])
                    loss = (F.smooth_l1_loss(out, yb, beta=huber_beta, reduction="none") * sw).mean()
                else:
                    loss = F.smooth_l1_loss(out, yb, beta=huber_beta)
                tot_cp += float(loss.item())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                model.emb.weight[model.pad].zero_()
            tot += float(loss.item())
            nb += 1
        if not (warmup > 0 and ep <= warmup):
            sched.step()
        pv = predict_torch(model, x_va) * scale
        mv = pred_metrics(pv, valid_ys, ph_va)
        rec = {"epoch": ep, "train_loss": round(tot / max(nb, 1), 5),
               "train_cp_loss": round(tot_cp / max(nb, 1), 5),
               "train_wdl_loss": round(tot_wdl / max(nb, 1), 5) if wdl_weight > 0 else None,
               "val_mae_cp": mv["mae_cp"], "val_rmse_cp": mv["rmse_cp"],
               "val_pearson": mv["pearson"], "val_sign_acc": mv["sign_accuracy"],
               "lr": round(opt.param_groups[0]["lr"], 6), "elapsed_s": round(time.time() - t0, 1)}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(name, json.dumps(rec), flush=True)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        torch.save(state, out_dir / "checkpoint_last.pt")
        if mv["mae_cp"] < best[0]:
            best = (mv["mae_cp"], ep, state, mv)
            torch.save(state, out_dir / "model.pt")
            export_nnue15(model, out_dir / "nnue.nz15", scale, layout)
    logf.close()
    if best[2] is None:
        best = (best[0], 0, {k: v.detach().clone() for k, v in model.state_dict().items()}, None)
    model.load_state_dict(best[2])
    export_nnue15(model, out_dir / "nnue.nz15", scale, layout)
    if best[3] is None:
        pv = predict_torch(model, x_va) * scale
        best = (best[0], best[1], best[2], pred_metrics(pv, valid_ys, ph_va))

    test_metrics = {}
    for tp in dcfg.get("test", []):
        tpath = ROOT / tp
        x_t, y_t, _, ph_t, _ = load_dataset(
            tpath, layout, dcfg.get("val_cp_key", "cp"), dcfg.get("val_wdl_key"), clip, "test")
        pt = predict_torch(model, x_t) * scale
        test_metrics[Path(tp).stem] = pred_metrics(pt, y_t, ph_t)
        print(name, "TEST", Path(tp).stem, test_metrics[Path(tp).stem]["mae_cp"], flush=True)
    n_params = sum(p.numel() for p in model.parameters() if p is not model.emb.weight) + in_size * hidden
    card = {
        "name": name, "arch": f"phase15_{layout}_{act}", "layout": layout, "act": act,
        "in_size": in_size, "hidden": hidden, "hidden2": hidden2, "scale": scale,
        "params_full": int(n_params), "config": cfg, "config_path": str(args.config),
        "best_epoch": best[1], "best_val": best[3], "val_metrics": best[3],
        "test_metrics": test_metrics, "train_rows": int(len(x_tr)),
        "train_source": dcfg["train"], "train_source_sha256": sha256_file(tr_path),
        "val_source": dcfg["val"], "val_source_sha256": sha256_file(va_path),
        "nnue_sha256": sha256_file(out_dir / "nnue.nz15"),
        "model_pt_sha256": sha256_file(out_dir / "model.pt"),
        "seed": seed, "epochs": epochs, "elapsed_s": round(time.time() - t0, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=1))
    print(name, "DONE best_epoch", best[1], "val_mae", best[0], "elapsed_s", round(time.time() - t0, 1),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
