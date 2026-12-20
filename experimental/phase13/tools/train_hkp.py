"""Phase 13: train HalfKP-style king-relative NNUE on Phase 12's Stockfish-distilled dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "artifacts/phase12/datasets/nnue_sf10"
CLEAN_B4 = ROOT / "artifacts/phase13/datasets/test_b4_clean.npz"
EXPANDED = ROOT / "artifacts/phase13/datasets/expanded_sf10/train.npz"
MODELS = ROOT / "artifacts/phase13/models"
FEAT_DIR = ROOT / "artifacts/phase13/features"
MAX_PIECES = 32
BASE_SIZE = 2 * 12 * 64
HYBRID_SIZE = BASE_SIZE + 2 * 8 * 12
KING_BUCKETS = 64
IN_SIZE = 2 * 64 * 12 * 64
HYBRID = False


def set_buckets(nb: int) -> None:
    global KING_BUCKETS, IN_SIZE, HYBRID
    HYBRID = nb == -1
    KING_BUCKETS = 8 if HYBRID else nb
    IN_SIZE = HYBRID_SIZE if HYBRID else 2 * nb * 12 * 64


def extract_hybrid(fens) -> np.ndarray:
    out = np.full((len(fens), 2 * MAX_PIECES), HYBRID_SIZE, dtype=np.int32)
    for i, fen in enumerate(fens):
        b = chess.Board(str(fen))
        persp = 0 if b.turn == chess.WHITE else 1
        ksq = b.king(chess.WHITE if persp == 0 else chess.BLACK)
        k = ksq if persp == 0 else ksq ^ 56
        f, r = k & 7, k >> 3
        kb = (4 if r >= 4 else 0) + (f if f < 4 else 7 - f)
        c = 0
        for sq, piece in b.piece_map().items():
            pt = piece.piece_type - 1
            own = 0 if ((piece.color == chess.WHITE) == (persp == 0)) else 1
            slot = own * 6 + pt
            s = sq if persp == 0 else sq ^ 56
            out[i, 2 * c] = persp * 768 + slot * 64 + s
            out[i, 2 * c + 1] = BASE_SIZE + persp * 96 + kb * 12 + slot
            c += 1
        assert c <= MAX_PIECES
    return out


def extract_features(fens, nb: int = 64) -> np.ndarray:
    if nb == -1:
        return extract_hybrid(fens)
    in_size = 2 * nb * 12 * 64
    out = np.full((len(fens), MAX_PIECES), in_size, dtype=np.int32)
    for i, fen in enumerate(fens):
        b = chess.Board(str(fen))
        persp = 0 if b.turn == chess.WHITE else 1
        ksq = b.king(chess.WHITE if persp == 0 else chess.BLACK)
        k = ksq if persp == 0 else ksq ^ 56
        if nb == 8:
            f, r = k & 7, k >> 3
            k = (4 if r >= 4 else 0) + (f if f < 4 else 7 - f)
        elif nb != 64:
            k = k % nb
        base = persp * (nb * 12 * 64)
        c = 0
        for sq, piece in b.piece_map().items():
            pt = piece.piece_type - 1
            own = 0 if ((piece.color == chess.WHITE) == (persp == 0)) else 1
            s = sq if persp == 0 else sq ^ 56
            out[i, c] = base + ((k * 12 + own * 6 + pt) * 64 + s)
            c += 1
        assert c <= MAX_PIECES
    return out


def load_split(name: str):
    nb = KING_BUCKETS
    in_size = IN_SIZE
    global PAD
    PAD = in_size
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    ktag = "hybrid" if HYBRID else f"kb{nb}"
    if name == "train_expanded":
        d = np.load(EXPANDED, allow_pickle=True)
    elif name == "test_b4_clean":
        d = np.load(CLEAN_B4, allow_pickle=True)
    else:
        d = np.load(DATA / f"{name}.npz", allow_pickle=True)
    cache = FEAT_DIR / f"{name}_{ktag}_n{len(d['fens'])}_v3.npy"
    if cache.exists():
        return np.load(cache), d["cp"].astype(np.float32), d["phase"], d["fens"]
    x = extract_hybrid(d["fens"]) if HYBRID else extract_features(d["fens"], nb)
    np.save(cache, x)
    return x, d["cp"].astype(np.float32), d["phase"], d["fens"]


class NnueHKP(nn.Module):
    def __init__(self, hidden=128, hidden2=32):
        super().__init__()
        in_size = IN_SIZE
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

    def forward(self, x):
        z = self.emb(x) + self.b0
        h = F.relu(z)
        h2 = F.relu(self.fc1(h))
        return self.fc2(h2).squeeze(-1)


def export_nnue(model: NnueHKP, path: Path, out_scale: float = 100.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = model.emb.weight.detach().numpy()[:IN_SIZE].astype("<f4")
    with open(path, "wb") as f:
        f.write(b"NZ13HKP1")
        np.array([1, IN_SIZE, model.emb.embedding_dim, model.fc1.out_features], dtype="<i4").tofile(f)
        np.float32(out_scale).tofile(f)
        w.tofile(f)
        model.b0.detach().numpy().astype("<f4").tofile(f)
        model.fc1.weight.detach().numpy().astype("<f4").tofile(f)
        model.fc1.bias.detach().numpy().astype("<f4").tofile(f)
        model.fc2.weight.detach().numpy().reshape(-1).astype("<f4").tofile(f)
        model.fc2.bias.detach().numpy().astype("<f4").tofile(f)


def load_nnue_numpy(path: str) -> dict:
    with open(path, "rb") as f:
        assert f.read(8) == b"NZ13HKP1"
        ver, in_size, h, h2 = np.fromfile(f, dtype="<i4", count=4)
        scale = float(np.fromfile(f, dtype="<f4", count=1)[0])
        emb = np.fromfile(f, dtype="<f4", count=in_size * h).reshape(in_size, h)
        b0 = np.fromfile(f, dtype="<f4", count=h)
        w1 = np.fromfile(f, dtype="<f4", count=h2 * h).reshape(h2, h)
        b1 = np.fromfile(f, dtype="<f4", count=h2)
        w2 = np.fromfile(f, dtype="<f4", count=h2)
        b2 = float(np.fromfile(f, dtype="<f4", count=1)[0])
    assert int(ver) == 1 and int(in_size) > 0 and (int(in_size) == HYBRID_SIZE or int(in_size) % 1536 == 0)
    return {"IN": int(in_size), "nb": int(in_size) // 1536, "H": int(h), "H2": int(h2), "scale": scale, "emb": emb, "b0": b0,
            "w1": w1, "b1": b1, "w2": w2, "b2": b2}


def forward_numpy(weights: dict, x: np.ndarray) -> np.ndarray:
    """Exact reference forward (float32) matching experimental/phase13/engine/nnue.hpp."""
    mask = x < weights["IN"]
    safe = np.where(mask, x, 0)
    acc = weights["b0"][None, :] + (weights["emb"][safe] * mask[:, :, None]).sum(axis=1)
    h1 = np.maximum(acc, 0.0)
    h2 = np.maximum(h1 @ weights["w1"].T + weights["b1"], 0.0)
    out = (h2 @ weights["w2"] + weights["b2"]) * weights["scale"]
    return out.astype(np.float32)


def predict_torch(model, x, batch=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(x), batch):
            out.append(model(torch.from_numpy(x[s:s + batch].astype(np.int64))).numpy())
    return np.concatenate(out).astype(np.float32)


def metrics(pred_cp, cp, phase=None):
    err = pred_cp.astype(np.float64) - cp.astype(np.float64)
    r = {"n": int(len(cp)), "mae_cp": round(float(np.abs(err).mean()), 2),
         "rmse_cp": round(float(np.sqrt((err ** 2).mean())), 2), "bias_cp": round(float(err.mean()), 2),
         "pearson": round(float(np.corrcoef(pred_cp, cp)[0, 1]), 4),
         "sign_accuracy": round(float(((pred_cp > 0) == (cp > 0)).mean()), 4)}
    if phase is not None:
        r["phases"] = {}
        for ph, nm in ((0, "opening"), (1, "middlegame"), (2, "endgame")):
            m = phase == ph
            if m.sum():
                e = err[m]
                r["phases"][nm] = {"n": int(m.sum()), "mae_cp": round(float(np.abs(e).mean()), 2),
                                   "pearson": round(float(np.corrcoef(pred_cp[m], cp[m])[0, 1]), 4),
                                   "sign_accuracy": round(float(((pred_cp[m] > 0) == (cp[m] > 0)).mean()), 4)}
    return r


def train_variant(name, hidden, epochs, batch, lr, seed, tr, va, test_sets, wd=1e-5, kb=64,
                  endgame_weight=1.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(14)
    out_dir = MODELS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = NnueHKP(hidden=hidden, hidden2=32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    x_tr, y_tr, ph_tr, _ = tr
    x_va, y_va, ph_va, _ = va
    y_tr_t = y_tr / 100.0
    y_va_100 = y_va
    n_tr = len(x_tr)
    log = open(out_dir / "metrics.jsonl", "w")
    best = (float("inf"), 0, None, None)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n_tr)
        tot, nb = 0.0, 0
        for s in range(0, n_tr, batch):
            rows = perm[s:s + batch]
            xb = torch.from_numpy(x_tr[rows].astype(np.int64))
            yb = torch.from_numpy(y_tr_t[rows])
            pred = model(xb)
            if endgame_weight != 1.0:
                phb = torch.from_numpy(ph_tr[rows].astype(np.int64))
                wb = torch.where(phb == 2, float(endgame_weight), 1.0)
                loss = (F.smooth_l1_loss(pred, yb, beta=2.0, reduction="none") * wb).mean()
            else:
                loss = F.smooth_l1_loss(pred, yb, beta=2.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                model.emb.weight[model.pad].zero_()
            tot += float(loss.item())
            nb += 1
        sched.step()
        pv = predict_torch(model, x_va) * 100.0
        mv = metrics(pv, y_va_100, ph_va)
        rec = {"epoch": ep, "train_huber": round(tot / max(nb, 1), 5), "val_mae_cp": mv["mae_cp"],
               "val_rmse_cp": mv["rmse_cp"], "val_pearson": mv["pearson"],
               "val_sign_acc": mv["sign_accuracy"], "lr": round(opt.param_groups[0]["lr"], 6),
               "elapsed_s": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(name, json.dumps(rec), flush=True)
        if mv["mae_cp"] < best[0]:
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best = (mv["mae_cp"], ep, state, mv)
            torch.save(state, out_dir / "model.pt")
            export_nnue(model, out_dir / "nnue_hkp.nz13")
    log.close()
    model.load_state_dict(best[2])
    export_nnue(model, out_dir / "nnue_hkp.nz13")
    weights = load_nnue_numpy(str(out_dir / "nnue_hkp.nz13"))
    # Verify numpy exporter matches torch on a sample of validation rows.
    sample = x_va[:2048]
    diff = float(np.abs(forward_numpy(weights, sample) - predict_torch(model, sample) * 100.0).max())
    test_metrics = {}
    for tname, (xt, yt, pht, _) in test_sets.items():
        pt = forward_numpy(weights, xt)
        test_metrics[tname] = metrics(pt, yt, pht)
    card = {"variant": name, "king_buckets": kb, "hybrid": HYBRID, "weight_decay": wd,
            "endgame_weight": endgame_weight,
            "features": "HalfKP-style (king bucket x 12 piece slots x 64 squares, 2 perspectives)",
            "in_size": IN_SIZE, "hidden": hidden, "hidden2": 32, "params": int(sum(p.numel() for p in model.parameters())),
            "best_epoch": best[1], "best_val": best[3], "export": str((out_dir / "nnue_hkp.nz13").relative_to(ROOT)),
            "export_sha256": hashlib.sha256((out_dir / "nnue_hkp.nz13").read_bytes()).hexdigest(),
            "numpy_vs_torch_max_diff_cp": diff, "test_metrics": test_metrics,
            "train_seconds": round(time.time() - t0, 1)}
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=1))
    return card


DEFAULT_CONFIG = {"variants": "hkp_h128,hkp_h256", "epochs": 12, "lr": 2e-3, "batch": 4096,
                  "seed": 13, "king_buckets": 64, "wd": 1e-5, "train_split": "train",
                  "endgame_weight": 1.0}


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    unknown = set(cfg) - set(DEFAULT_CONFIG)
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    out = dict(DEFAULT_CONFIG)
    out.update(cfg)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    for k, v in DEFAULT_CONFIG.items():
        ap.add_argument("--" + k.replace("_", "-"), default=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    cfg = load_config(args.config) if args.config else dict(DEFAULT_CONFIG)
    for k in DEFAULT_CONFIG:
        if hasattr(args, k):
            cfg[k] = getattr(args, k)
    for k, v in cfg.items():
        setattr(args, k, v)
    set_buckets(args.king_buckets)
    PAD = IN_SIZE
    MODELS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    names = ("train", "val", "test_v4", "test_b3", "test_b4", "test_b4_clean")
    if args.train_split != "train":
        names = names + (args.train_split,)
    splits = {n: load_split(n) for n in names}
    print("features ready", round(time.time() - t0, 1), "s", {k: v[0].shape for k, v in splits.items()}, flush=True)
    tr, va = splits[args.train_split], splits["val"]
    tests = {k: splits[k] for k in ("test_v4", "test_b3", "test_b4", "test_b4_clean")}
    registry = []
    for spec in args.variants.split(","):
        spec = spec.strip()
        if not spec:
            continue
        import re
        m = re.search(r"_h(\d+)", spec)
        if not m:
            raise SystemExit(f"variant name {spec!r} must contain _h<N>")
        hidden = int(m.group(1))
        card = train_variant(spec, hidden, args.epochs, args.batch, args.lr, args.seed, tr, va, tests,
                             wd=args.wd, kb=args.king_buckets, endgame_weight=args.endgame_weight)
        registry.append({"name": spec, "train_split": args.train_split, "king_buckets": args.king_buckets, "hidden": hidden, "best_epoch": card["best_epoch"],
                         "endgame_weight": args.endgame_weight,
                         "val_mae_cp": card["best_val"]["mae_cp"], "val_pearson": card["best_val"]["pearson"],
                         "export": card["export"], "export_sha256": card["export_sha256"]})
    reg_path = MODELS / "experiment_registry.json"
    existing = []
    if reg_path.exists():
        try:
            existing = json.loads(reg_path.read_text()).get("variants", [])
        except Exception:
            existing = []
    by_name = {e["name"]: e for e in existing}
    for e in registry:
        by_name[e["name"]] = e
    reg_path.write_text(json.dumps({"variants": list(by_name.values()), "last_run": {
        "seed": args.seed, "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
        "king_buckets": args.king_buckets, "wd": args.wd}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
