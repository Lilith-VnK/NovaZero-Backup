"""Phase 12 trainer/exporter for the 768-input perspective NNUE (NZ12NNUE binary format).

Experiments (ablation registry):
  main     : Stockfish-cp target, H=256, H2=32
  h128     : Stockfish-cp target, H=128, H2=32 (capacity ablation)
  wdl_game : GM game-outcome target converted to cp, H=256 (teacher/target ablation)

Run: python3 -m experimental.phase12.tools.train --epochs 14 --batch 4096
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(ROOT, "artifacts/phase12/datasets/nnue_sf10")
MODELS = os.path.join(ROOT, "artifacts/phase12/models")
FEAT_CACHE = os.path.join(MODELS, "_features_v1")
IN_SIZE = 1536


def extract_features(fens):
    offsets = np.zeros(len(fens) + 1, dtype=np.int64)
    idx = np.empty(len(fens) * 32, dtype=np.int16)
    cnt = 0
    for i, fen in enumerate(fens):
        b = chess.Board(str(fen))
        persp = 0 if b.turn == chess.WHITE else 1
        for sq, piece in b.piece_map().items():
            pt = piece.piece_type - 1
            own = 0 if ((piece.color == chess.WHITE) == (persp == 0)) else 1
            s = sq if persp == 0 else (sq ^ 56)
            idx[cnt] = persp * 768 + own * 384 + pt * 64 + s
            cnt += 1
        offsets[i + 1] = cnt
    return offsets, idx[:cnt].copy()


def load_features(split: str):
    os.makedirs(FEAT_CACHE, exist_ok=True)
    cache = os.path.join(FEAT_CACHE, f"{split}.npz")
    if os.path.isfile(cache):
        d = np.load(cache)
        return d["offsets"], d["indices"]
    d = np.load(os.path.join(DATA, f"{split}.npz"), allow_pickle=True)
    offs, idx = extract_features(d["fens"])
    np.savez(cache, offsets=offs, indices=idx)
    return offs, idx


def game_wdl_target_cp(split: str) -> np.ndarray:
    d = np.load(os.path.join(ROOT, f"artifacts/phase6/union_v3/{split}.npz"), allow_pickle=True)
    wdl = d["wdl"].astype(np.float64)
    same = np.load(os.path.join(DATA, f"{split}.npz"), allow_pickle=True)["fens"]
    assert len(same) == len(d["fens"]) and str(same[0]) == str(d["fens"][0])
    exp_score = wdl[:, 0] + 0.5 * wdl[:, 1]
    exp_score = np.clip(exp_score, 1e-3, 1 - 1e-3)
    cp = 400.0 * np.log10(exp_score / (1 - exp_score))
    return np.clip(cp, -1500, 1500).astype(np.float32)


class Nnue(nn.Module):
    def __init__(self, hidden=256, hidden2=32):
        super().__init__()
        self.emb = nn.EmbeddingBag(IN_SIZE, hidden, mode="sum")
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.b0 = nn.Parameter(torch.zeros(hidden))
        self.fc1 = nn.Linear(hidden, hidden2)
        self.fc2 = nn.Linear(hidden2, 1)
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.fc2.weight, 0.0, 0.05)

    def forward(self, inp, offsets):
        z = self.emb(inp, offsets) + self.b0
        h = F.relu(z)
        h2 = F.relu(self.fc1(h))
        return self.fc2(h2).squeeze(-1)


def export_nnue(model: Nnue, path: str, out_scale: float = 100.0) -> None:
    with open(path, "wb") as f:
        f.write(b"NZ12NNUE")
        np.array([1, IN_SIZE, model.emb.embedding_dim, model.fc1.out_features], dtype="<i4").tofile(f)
        np.float32(out_scale).tofile(f)
        model.emb.weight.detach().numpy().astype("<f4").tofile(f)
        model.b0.detach().numpy().astype("<f4").tofile(f)
        model.fc1.weight.detach().numpy().astype("<f4").tofile(f)
        model.fc1.bias.detach().numpy().astype("<f4").tofile(f)
        model.fc2.weight.detach().numpy().reshape(-1).astype("<f4").tofile(f)
        model.fc2.bias.detach().numpy().astype("<f4").tofile(f)


def load_nnue_numpy(path: str) -> dict:
    with open(path, "rb") as f:
        assert f.read(8) == b"NZ12NNUE"
        ver, in_size, h, h2 = np.fromfile(f, dtype="<i4", count=4)
        scale = float(np.fromfile(f, dtype="<f4", count=1)[0])
        emb = np.fromfile(f, dtype="<f4", count=in_size * h).reshape(in_size, h)
        b0 = np.fromfile(f, dtype="<f4", count=h)
        w1 = np.fromfile(f, dtype="<f4", count=h2 * h).reshape(h2, h)
        b1 = np.fromfile(f, dtype="<f4", count=h2)
        w2 = np.fromfile(f, dtype="<f4", count=h2)
        b2 = float(np.fromfile(f, dtype="<f4", count=1)[0])
    assert int(ver) == 1 and int(in_size) == IN_SIZE
    return {"H": int(h), "H2": int(h2), "scale": scale, "emb": emb, "b0": b0,
            "w1": w1, "b1": b1, "w2": w2, "b2": b2}


def forward_numpy(weights: dict, fens) -> np.ndarray:
    """Exact reference forward (float32) matching experimental/phase12/engine/nnue.hpp."""
    out = np.zeros(len(fens), dtype=np.float32)
    for i, fen in enumerate(fens):
        b = chess.Board(str(fen))
        side = 0 if b.turn == chess.WHITE else 1
        feats = []
        for sq, piece in b.piece_map().items():
            pt = piece.piece_type - 1
            own = 0 if ((piece.color == chess.WHITE) == (side == 0)) else 1
            s = sq if side == 0 else (sq ^ 56)
            feats.append(side * 768 + own * 384 + pt * 64 + s)
        acc = weights["b0"] + weights["emb"][feats].sum(axis=0)
        h1 = np.maximum(acc, 0.0)
        h2 = np.maximum(weights["w1"] @ h1 + weights["b1"], 0.0)
        val = float(np.dot(weights["w2"], h2) + weights["b2"]) * weights["scale"]
        out[i] = val
    return out


def train_variant(name: str, target_mode: str, hidden: int, epochs: int, batch: int, lr: float,
                  seed: int, tr, va):
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir = os.path.join(MODELS, name)
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(14)
    model = Nnue(hidden=hidden, hidden2=32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    tr_off, tr_idx, tr_y = tr["offsets"], tr["indices"], tr["y"]
    va_off, va_idx, va_y = va["offsets"], va["indices"], va["y"]
    n_tr, n_va = len(tr_y), len(va_y)
    log_path = os.path.join(out_dir, "metrics.jsonl")
    open(log_path, "w").close()
    best_mae = float("inf")
    best_epoch = 0
    best_state = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        total_loss = 0.0
        nb = 0
        for start in range(0, n_tr, batch):
            idxs = perm[start:start + batch].numpy()
            # Build batched CSR by concatenating each row's feature slice.
            pieces = []
            b_off = np.zeros(len(idxs) + 1, dtype=np.int64)
            pos = 0
            for j, row in enumerate(idxs):
                a, b = tr_off[row], tr_off[row + 1]
                pieces.append(tr_idx[a:b])
                pos += b - a
                b_off[j + 1] = pos
            inp = torch.from_numpy(np.concatenate(pieces).astype(np.int64))
            offsets = torch.from_numpy(b_off[:-1])
            y = torch.from_numpy(tr_y[idxs])
            pred = model(inp, offsets)
            loss = F.smooth_l1_loss(pred, y, beta=2.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.item())
            nb += 1
        sched.step()
        # Validation in chunks of 4096 rows.
        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, n_va, 4096):
                idxs = np.arange(start, min(start + 4096, n_va))
                pieces = []
                b_off = np.zeros(len(idxs) + 1, dtype=np.int64)
                pos = 0
                for j, row in enumerate(idxs):
                    a, b = va_off[row], va_off[row + 1]
                    pieces.append(va_idx[a:b])
                    pos += b - a
                    b_off[j + 1] = pos
                inp = torch.from_numpy(np.concatenate(pieces).astype(np.int64))
                offsets = torch.from_numpy(b_off[:-1])
                preds.append(model(inp, offsets).numpy())
        pred = np.concatenate(preds).astype(np.float32)
        mae_cp = float(np.abs(pred - va_y).mean() * 100.0)
        mse_cp = float(((pred - va_y) ** 2).mean() * 10000.0)
        corr = float(np.corrcoef(pred, va_y)[0, 1])
        sign_acc = float(((pred > 0) == (va_y > 0)).mean())
        rec = {"epoch": ep, "train_huber": round(total_loss / max(1, nb), 5),
               "val_mae_cp": round(mae_cp, 2), "val_rmse_cp": round(math.sqrt(mse_cp), 2),
               "val_pearson": round(corr, 4), "val_sign_acc": round(sign_acc, 4),
               "lr": round(opt.param_groups[0]["lr"], 6), "elapsed_s": round(time.time() - t0, 1)}
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(name, json.dumps(rec), flush=True)
        if mae_cp < best_mae:
            best_mae = mae_cp
            best_epoch = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(out_dir, "model.pt"))
            export_nnue(model, os.path.join(out_dir, f"nnue768_{name}.nz12"))
    # Reload best state and export final artifacts.
    model.load_state_dict(best_state)
    model_path = os.path.join(out_dir, "model.pt")
    export_path = os.path.join(out_dir, f"nnue768_{name}.nz12")
    export_nnue(model, export_path)

    # Detailed evaluation of the best checkpoint.
    w = load_nnue_numpy(export_path)
    val_d = np.load(os.path.join(DATA, "val.npz"), allow_pickle=True)
    val_fens = val_d["fens"]
    val_cp = val_d["cp"].astype(np.float32)
    val_phase = val_d["phase"]
    ref = forward_numpy(w, val_fens[:512])
    # torch vs numpy parity on the same rows
    model.eval()
    with torch.no_grad():
        idxs = np.arange(512)
        pieces, b_off, pos = [], np.zeros(513, dtype=np.int64), 0
        for j, row in enumerate(idxs):
            a, b = va_off[row], va_off[row + 1]
            pieces.append(va_idx[a:b]); pos += b - a; b_off[j + 1] = pos
        torch_pred = model(torch.from_numpy(np.concatenate(pieces).astype(np.int64)),
                           torch.from_numpy(b_off[:-1])).numpy() * 100.0
    parity_torch_numpy = float(np.abs(torch_pred - ref).max())
    metric = {"variant": name, "target_mode": target_mode, "hidden": hidden, "hidden2": 32,
              "epochs": epochs, "best_epoch": best_epoch, "batch": batch, "lr": lr, "seed": seed,
              "train_rows": int(n_tr), "val_rows": int(n_va),
              "best_val_mae_cp_vs_training_target": round(best_mae, 2),
              "torch_numpy_max_abs_diff_cp": round(parity_torch_numpy, 6),
              "export_path": os.path.relpath(export_path, ROOT),
              "export_sha256": sha256(export_path)}
    # Validate all val rows with the numpy reference? Use torch for full val metrics (same code path).
    # Phase-sliced metrics vs SF cp target on the val split.
    sf_val_cp = val_d["cp"].astype(np.float32)
    full_pred = []
    with torch.no_grad():
        for start in range(0, n_va, 8192):
            idxs = np.arange(start, min(start + 8192, n_va))
            pieces, b_off, pos = [], np.zeros(len(idxs) + 1, dtype=np.int64), 0
            for j, row in enumerate(idxs):
                a, b = va_off[row], va_off[row + 1]
                pieces.append(va_idx[a:b]); pos += b - a; b_off[j + 1] = pos
            full_pred.append(model(torch.from_numpy(np.concatenate(pieces).astype(np.int64)),
                                   torch.from_numpy(b_off[:-1])).numpy())
    full_pred = np.concatenate(full_pred).astype(np.float32) * 100.0
    metric["val_sf_cp_mae"] = round(float(np.abs(full_pred - sf_val_cp).mean()), 2)
    metric["val_sf_cp_pearson"] = round(float(np.corrcoef(full_pred, sf_val_cp)[0, 1]), 4)
    metric["val_sf_sign_acc"] = round(float(((full_pred > 0) == (sf_val_cp > 0)).mean()), 4)
    metric["val_phase_sf_cp_mae"] = {
        f"phase_{i}": round(float(np.abs(full_pred[val_phase == i] - sf_val_cp[val_phase == i]).mean()), 2)
        for i in range(3) if (val_phase == i).any()}
    # Test-set metrics vs Stockfish cp (frozen splits, never trained).
    metric["test_sets"] = {}
    for split in ("test_v4", "test_b3", "test_b4"):
        td = np.load(os.path.join(DATA, f"{split}.npz"), allow_pickle=True)
        t_off, t_idx = load_features(split)
        pred_t = []
        with torch.no_grad():
            for start in range(0, len(td["cp"]), 8192):
                idxs = np.arange(start, min(start + 8192, len(td["cp"])))
                pieces, b_off, pos = [], np.zeros(len(idxs) + 1, dtype=np.int64), 0
                for j, row in enumerate(idxs):
                    a, b = t_off[row], t_off[row + 1]
                    pieces.append(t_idx[a:b]); pos += b - a; b_off[j + 1] = pos
                pred_t.append(model(torch.from_numpy(np.concatenate(pieces).astype(np.int64)),
                                    torch.from_numpy(b_off[:-1])).numpy())
        pred_t = np.concatenate(pred_t).astype(np.float32) * 100.0
        cp_t = td["cp"].astype(np.float32)
        metric["test_sets"][split] = {
            "rows": int(len(cp_t)),
            "mae_cp": round(float(np.abs(pred_t - cp_t).mean()), 2),
            "pearson": round(float(np.corrcoef(pred_t, cp_t)[0, 1]), 4),
            "sign_acc": round(float(((pred_t > 0) == (cp_t > 0)).mean()), 4),
        }
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metric, fh, indent=1)
    with open(os.path.join(out_dir, "model_card.json"), "w") as fh:
        json.dump({"name": f"nz12_nnue768_{name}", "architecture": f"768-feature side-to-move perspective embedding (1536 rows across both perspectives) -> {hidden} (ReLU) -> 32 (ReLU) -> 1 scalar cp/100",
                   "input": "side-to-move perspective x own/opponent x 6 piece types x 64 mirrored squares (768 active rows of 1536-row table)",
                   "out_scale": 100.0, "format": "NZ12NNUE v1 float32", "metrics": metric}, fh, indent=1)
    return metric


def sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--variants", default="main,h128,wdl_game")
    args = ap.parse_args()
    os.makedirs(MODELS, exist_ok=True)
    tr_d = np.load(os.path.join(DATA, "train.npz"), allow_pickle=True)
    va_d = np.load(os.path.join(DATA, "val.npz"), allow_pickle=True)
    tr_off, tr_idx = load_features("train")
    va_off, va_idx = load_features("val")
    sf_tr_y = (tr_d["cp"].astype(np.float32) / 100.0)
    sf_va_y = (va_d["cp"].astype(np.float32) / 100.0)
    wdl_tr_y = (game_wdl_target_cp("train") / 100.0)
    wdl_va_y = (game_wdl_target_cp("val") / 100.0)
    registry = []
    specs = {
        "main": ("sf_cp", 256, sf_tr_y, sf_va_y),
        "h128": ("sf_cp", 128, sf_tr_y, sf_va_y),
        "wdl_game": ("game_wdl", 256, wdl_tr_y, wdl_va_y),
    }
    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        target_mode, hidden, ty, vy = specs[name]
        tr = {"offsets": tr_off, "indices": tr_idx, "y": ty}
        va = {"offsets": va_off, "indices": va_idx, "y": vy}
        metric = train_variant(name, target_mode, hidden, args.epochs, args.batch, args.lr,
                               args.seed, tr, va)
        registry.append(metric)
        with open(os.path.join(MODELS, "experiment_registry.json"), "w") as fh:
            json.dump({"phase": 12, "experiments": registry}, fh, indent=1)


if __name__ == "__main__":
    main()
