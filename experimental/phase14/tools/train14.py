"""NovaZero Phase 14: config-driven NNUE trainer (hybrid and KB8PS architectures, cp + WDL objectives).

Usage:
  python3 -m experimental.phase14.tools.train14 --config configs/phase14_hybrid_sf12.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[3]
HYBRID_SIZE = 2 * 12 * 64 + 2 * 8 * 12          # 1,728
KBPS_UNIT = 8 * 12 * 64                         # 6,144 per perspective
HYB2_SIZE = HYBRID_SIZE + 2 * KBPS_UNIT         # 14,016
MAX_PIECES = 32
FEAT_CACHE = ROOT / "artifacts/phase14/features"


def in_size_for(arch: str) -> int:
    if arch == "hybrid":
        return HYBRID_SIZE
    if arch == "hyb2":
        return HYB2_SIZE
    raise ValueError(f"unknown arch {arch!r}")


def _features_for_fen(fen: str, arch: str):
    b = chess.Board(fen)
    persp = 0 if b.turn == chess.WHITE else 1
    ksq = b.king(chess.WHITE if persp == 0 else chess.BLACK)
    k = ksq if persp == 0 else ksq ^ 56
    f, r = k & 7, k >> 3
    kb = (4 if r >= 4 else 0) + (f if f < 4 else 7 - f)
    feats = []
    for sq, piece in b.piece_map().items():
        pt = piece.piece_type - 1
        own = 0 if ((piece.color == chess.WHITE) == (persp == 0)) else 1
        slot = own * 6 + pt
        s = sq if persp == 0 else sq ^ 56
        base = persp * 768 + slot * 64 + s
        kingf = 2 * 12 * 64 + persp * 96 + kb * 12 + slot
        if arch == "hybrid":
            feats.extend((base, kingf))
        elif arch == "hyb2":
            kbpf = HYBRID_SIZE + persp * KBPS_UNIT + ((kb * 12 + slot) * 64 + s)
            feats.extend((base, kingf, kbpf))
    return feats


def extract_features(fens, arch: str) -> np.ndarray:
    in_size = in_size_for(arch)
    width = (2 if arch == "hybrid" else 3) * MAX_PIECES
    out = np.full((len(fens), width), in_size, dtype=np.int32)
    for i, fen in enumerate(fens):
        fs = _features_for_fen(str(fen), arch)
        out[i, : len(fs)] = fs
    return out


def load_features(fens, arch: str, cache_tag: str, source_sha: str) -> np.ndarray:
    FEAT_CACHE.mkdir(parents=True, exist_ok=True)
    cache = FEAT_CACHE / f"{arch}_{cache_tag}_n{len(fens)}.npy"
    meta = FEAT_CACHE / f"{arch}_{cache_tag}_n{len(fens)}.json"
    if cache.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if m.get("source_sha256") == source_sha and m.get("arch") == arch:
            return np.load(cache)
    x = extract_features(fens, arch)
    np.save(cache, x)
    meta.write_text(json.dumps({"arch": arch, "rows": int(len(fens)), "source_sha256": source_sha,
                                "width": int(x.shape[1])}))
    return x


class Nnue14(nn.Module):
    def __init__(self, in_size: int, hidden: int = 128, hidden2: int = 32, use_wdl: bool = False):
        super().__init__()
        self.in_size = in_size
        self.pad = in_size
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
        h = F.relu(z)
        h2 = F.relu(self.fc1(h))
        cp = self.fc2(h2).squeeze(-1)
        if self.wdl_head is not None:
            return cp, self.wdl_head(h2)
        return cp


def export_nnue14(model: Nnue14, path: Path, out_scale: float = 100.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = model.emb.weight.detach().numpy()[: model.in_size].astype("<f4")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b"NZ14NNU1")
        np.array([1, model.in_size, model.emb.embedding_dim, model.fc1.out_features], dtype="<i4").tofile(f)
        np.float32(out_scale).tofile(f)
        w.tofile(f)
        model.b0.detach().numpy().astype("<f4").tofile(f)
        model.fc1.weight.detach().numpy().astype("<f4").tofile(f)
        model.fc1.bias.detach().numpy().astype("<f4").tofile(f)
        model.fc2.weight.detach().numpy().reshape(-1).astype("<f4").tofile(f)
        model.fc2.bias.detach().numpy().reshape(-1).astype("<f4").tofile(f)
    tmp.replace(path)


def predict_torch(model: Nnue14, x: np.ndarray, batch: int = 8192):
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(x), batch):
            r = model(torch.from_numpy(x[s:s + batch].astype(np.int64)))
            outs.append((r[0] if isinstance(r, tuple) else r).numpy())
    return np.concatenate(outs).astype(np.float32)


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
                r["phases"][nm] = {
                    "n": int(m.sum()), "mae_cp": round(float(np.abs(e).mean()), 2),
                    "pearson": round(float(np.corrcoef(pred_cp[m], cp[m])[0, 1]), 4),
                    "sign_accuracy": round(float(((pred_cp[m] > 0) == (cp[m] > 0)).mean()), 4)}
    return r


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path: Path, arch: str, cp_key: str, wdl_key, clip: int, cache_tag: str, max_rows: int = 0):
    d = np.load(path, allow_pickle=True)
    n = len(d["fens"])
    if max_rows and max_rows < n:
        # Deterministic stride-free prefix for smoke runs only.
        idx = np.arange(max_rows)
    else:
        idx = np.arange(n)
    fens = d["fens"][idx]
    cp = d[cp_key][idx].astype(np.float32)
    if clip:
        cp = np.clip(cp, -clip, clip)
    wdl = d[wdl_key][idx].astype(np.float32) if (wdl_key and wdl_key in d.files) else None
    phase = d["phase"][idx] if "phase" in d.files else None
    x = load_features(fens, arch, cache_tag, sha256_file(path))
    if len(idx) != len(fens):
        pass
    return x, cp, wdl, phase, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    mcfg, dcfg, tcfg = cfg["model"], cfg["data"], cfg["train"]
    name = args.name or mcfg["name"]
    arch = mcfg["arch"]
    hidden = int(mcfg.get("hidden", 128))
    hidden2 = int(mcfg.get("hidden2", 32))
    scale = float(mcfg.get("scale", 100.0))
    epochs = int(args.epochs or tcfg.get("epochs", 12))
    batch = int(tcfg.get("batch", 4096))
    lr = float(tcfg.get("lr", 0.002))
    wd = float(tcfg.get("weight_decay", 1e-5))
    seed = int(tcfg.get("seed", 14))
    huber_beta = float(tcfg.get("huber_beta", 2.0))
    wdl_weight = float(tcfg.get("wdl_weight", 0.0))
    clip = int(dcfg.get("clip_cp", 2000))
    threads = int(tcfg.get("threads", 4))
    out_dir = ROOT / cfg.get("out_dir", f"artifacts/phase14/models/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)

    in_size = in_size_for(arch)
    model = Nnue14(in_size, hidden, hidden2, use_wdl=wdl_weight > 0)
    t0 = time.time()
    tr_path = ROOT / dcfg["train"]
    x_tr, y_tr, wdl_tr, ph_tr, tr_n = load_dataset(
        tr_path, arch, dcfg.get("train_cp_key", "cp"), dcfg.get("train_wdl_key"),
        clip, "train", int(args.max_rows or dcfg.get("max_rows", 0)))
    va_path = ROOT / dcfg["val"]
    x_va, y_va, wdl_va, ph_va, _ = load_dataset(
        va_path, arch, dcfg.get("val_cp_key", "cp"), dcfg.get("val_wdl_key"), clip, "val")
    print(f"[{name}] arch={arch} in={in_size} H={hidden} H2={hidden2} train={len(x_tr)} val={len(x_va)} "
          f"wdl_weight={wdl_weight} feat_s={time.time()-t0:.1f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    y_tr_t = y_tr / 100.0
    if wdl_weight > 0 and wdl_tr is None:
        raise ValueError("wdl_weight > 0 requires train_wdl_key in training data")
    logf = open(out_dir / "metrics.jsonl", "w")
    best = (float("inf"), 0, None, None)
    n_tr = len(x_tr)
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n_tr)
        tot, tot_cp, tot_wdl, nb = 0.0, 0.0, 0.0, 0
        for s in range(0, n_tr, batch):
            rows = perm[s:s + batch]
            xb = torch.from_numpy(x_tr[rows].astype(np.int64))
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
        sched.step()
        pv = predict_torch(model, x_va) * scale
        mv = pred_metrics(pv, y_va, ph_va)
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
            export_nnue14(model, out_dir / "nnue.nz14", scale)
    logf.close()
    model.load_state_dict(best[2])
    export_nnue14(model, out_dir / "nnue.nz14", scale)

    # Evaluate best checkpoint on frozen deep test sets.
    test_metrics = {}
    for tp in dcfg.get("test", []):
        tpath = ROOT / tp
        x_t, y_t, _, ph_t, _ = load_dataset(
            tpath, arch, dcfg.get("val_cp_key", "cp"), dcfg.get("val_wdl_key"), clip, "test")
        pt = predict_torch(model, x_t) * scale
        test_metrics[Path(tp).stem] = pred_metrics(pt, y_t, ph_t)
        print(name, "TEST", Path(tp).stem, json.dumps(test_metrics[Path(tp).stem]["mae_cp"]), flush=True)
    card = {
        "name": name, "arch": arch, "in_size": in_size, "hidden": hidden, "hidden2": hidden2,
        "scale": scale, "config": cfg, "config_path": str(args.config), "best_epoch": best[1],
        "best_val": best[3], "val_metrics": best[3], "test_metrics": test_metrics,
        "train_rows": int(len(x_tr)), "train_source": dcfg["train"],
        "train_source_sha256": sha256_file(tr_path), "val_source": dcfg["val"],
        "val_source_sha256": sha256_file(va_path),
        "nnue_sha256": sha256_file(out_dir / "nnue.nz14"),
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
