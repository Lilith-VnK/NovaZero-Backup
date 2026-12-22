"""Style/condition heads: position-type classifier and human-GM move distribution.

Trains on real human games extracted by novazero.human_data (Lichess rated shards, CC0).
The exported numpy model is used by novazero.hybrid for risk-aware move selection and by the
relevance metrics (recall@k / nDCG on the judged human-move query set).
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from . import board as B
from .encoding import NUM_POLICY, legal_policy_map
from .features import NUM_FEATURES_PADDED, extract_features

TYPE_NAMES = [
    "opening",
    "middlegame_quiet",
    "middlegame_tactical",
    "endgame_quiet",
    "endgame_tactical",
]
NUM_TYPES = len(TYPE_NAMES)
ENDGAME_NONPAWN = 13
OPENING_MAX_FULLMOVE = 10
OPENING_MIN_NONPAWN = 44
NONPAWN_VALUE = {2: 3, 3: 3, 4: 5, 5: 9}
PIECE_BOARD_VALUE = {2: 3, 3: 3, 4: 5, 5: 9}


def _label(opening: bool, endgame: bool, tactical: bool) -> int:
    if endgame:
        return 4 if tactical else 3
    if opening:
        return 0
    return 2 if tactical else 1


def _tactical_capture(victim_val: int, attacker_val: int) -> bool:
    return victim_val >= 3 and victim_val >= attacker_val


def type_label_chess(board, legal=None) -> int:
    """Rule-based position-type label on a python-chess board (training data)."""
    nonpawn = 0
    for piece in board.piece_map().values():
        if piece.piece_type in (2, 3, 4, 5):
            nonpawn += PIECE_BOARD_VALUE[piece.piece_type]
    endgame = nonpawn <= ENDGAME_NONPAWN
    opening = board.fullmove_number <= OPENING_MAX_FULLMOVE and nonpawn >= OPENING_MIN_NONPAWN
    if legal is None:
        legal = list(board.legal_moves)
    tactical = board.is_check()
    if not tactical:
        for m in legal:
            if not board.is_capture(m):
                continue
            victim = board.piece_at(m.to_square)
            attacker = board.piece_at(m.from_square)
            vv = PIECE_BOARD_VALUE.get(victim.piece_type, 1) if victim else 1
            av = PIECE_BOARD_VALUE.get(attacker.piece_type, 1) if attacker else 1
            if _tactical_capture(vv, av):
                tactical = True
                break
    return _label(opening, endgame, tactical)


def type_label_board(bd: B.Board, legal=None) -> int:
    """Rule-based position-type label on a NovaZero board (runtime inference)."""
    nonpawn = 0
    board = bd.board
    for p in board:
        if p:
            nonpawn += NONPAWN_VALUE.get(abs(p), 0)
    endgame = nonpawn <= ENDGAME_NONPAWN
    opening = bd.fullmove <= OPENING_MAX_FULLMOVE and nonpawn >= OPENING_MIN_NONPAWN
    if legal is None:
        legal = bd.legal_moves()
    tactical = bd.in_check()
    if not tactical:
        for m in legal:
            to = B.move_to(m)
            frm = B.move_from(m)
            victim = board[to]
            if victim == 0 and to == bd.ep and abs(board[frm]) == B.PAWN:
                victim = B.PAWN * (1 if board[frm] < 0 else -1)
            if victim == 0:
                continue
            vv = NONPAWN_VALUE.get(abs(victim), 1)
            av = NONPAWN_VALUE.get(abs(board[frm]), 1)
            if _tactical_capture(vv, av):
                tactical = True
                break
    return _label(opening, endgame, tactical)


def position_type_from_fen(fen: str) -> int:
    return type_label_board(B.Board(fen))


class StyleNet:
    """Torch model factory kept lazy so numpy-only runtime avoids importing torch."""

    @staticmethod
    def build(H: int = 64, H2: int = 64, dropout: float = 0.0):
        import torch
        import torch.nn as nn

        class _StyleNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.EmbeddingBag(NUM_FEATURES_PADDED, H, mode="sum")
                nn.init.normal_(self.emb.weight, std=0.01)
                self.b0 = nn.Parameter(torch.zeros(H))
                self.fc1 = nn.Linear(H, H2)
                self.b1 = nn.Parameter(torch.zeros(H2))
                self.type_head = nn.Linear(H2, NUM_TYPES)
                self.pol = nn.Linear(H2, NUM_POLICY)
                self.drop = nn.Dropout(dropout) if dropout > 0 else None

            def forward(self, inputs, offsets):
                z = self.emb(inputs, offsets) + self.b0
                z = torch.clamp(z, 0.0, 1.0)
                h = self.fc1(z)
                h = torch.clamp(h, 0.0, 1.0)
                if self.drop is not None:
                    h = self.drop(h)
                return self.type_head(h), self.pol(h)

            def forward_features(self, features):
                mask = features < NUM_FEATURES_PADDED - 1
                inputs = features[mask]
                lengths = mask.sum(dim=1)
                offsets = torch.cumsum(lengths, dim=0) - lengths
                return self.forward(inputs, offsets)

        return _StyleNet()


def _masked_policy_logprob(logits, legal_idx, legal_len, target=None):
    import torch
    import torch.nn.functional as F

    Bn = logits.shape[0]
    masked = torch.full_like(logits, -1e9)
    ar = torch.arange(Bn, device=logits.device).unsqueeze(1)
    cols = torch.arange(legal_idx.shape[1], device=logits.device).unsqueeze(0)
    valid = cols < legal_len.unsqueeze(1)
    safe = torch.where(valid, legal_idx.long(), torch.zeros_like(legal_idx.long()))
    masked[ar, safe] = logits[ar, safe]
    logp = F.log_softmax(masked, dim=-1)
    if target is None:
        return logp.gather(1, safe), valid
    return logp.gather(1, target.unsqueeze(1)).squeeze(1), valid


def _build_legal_batch(legal_offsets, legal_idx, idx, max_moves: int | None = None):
    rows = []
    for i in idx:
        s, e = int(legal_offsets[i]), int(legal_offsets[i + 1])
        rows.append(legal_idx[s:e])
    if max_moves is None:
        max_moves = max((len(r) for r in rows), default=1)
    buf = np.full((len(rows), max_moves), -1, dtype=np.int64)
    lens = np.zeros(len(rows), dtype=np.int64)
    for k, r in enumerate(rows):
        buf[k, :len(r)] = r
        lens[k] = len(r)
    return buf, lens


def train(config_path: str) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import yaml

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    sc = cfg["style_model"]
    seed = int(sc.get("seed", 1234))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data_path = cfg["human_data"]["out"]
    data = np.load(data_path)
    feats = data["feats"].astype(np.int64)
    move_idx = data["move_idx"].astype(np.int64)
    legal_offsets = data["legal_offsets"]
    legal_idx = data["legal_idx"]
    type_label = data["type_label"].astype(np.int64)
    split_id = data["split_id"]

    train_idx = np.where(split_id == 0)[0]
    val_idx = np.where(split_id == 1)[0]
    test_idx = np.where(split_id == 2)[0]
    max_train = int(sc.get("max_train_positions", 120000))
    max_eval = int(sc.get("max_eval_positions", 15000))
    if len(train_idx) > max_train:
        train_idx = rng.choice(train_idx, max_train, replace=False)
    if len(val_idx) > max_eval:
        val_idx = rng.choice(val_idx, max_eval, replace=False)
    if len(test_idx) > max_eval:
        test_idx = rng.choice(test_idx, max_eval, replace=False)

    model = StyleNet.build(int(sc.get("H", 64)), int(sc.get("H2", 64)), float(sc.get("dropout", 0.0)))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(sc.get("lr", 0.003)),
                            weight_decay=float(sc.get("weight_decay", 1e-4)))
    batch = int(sc.get("batch_size", 512))
    epochs = int(sc.get("epochs", 8))
    pol_w = float(sc.get("policy_loss_weight", 1.0))
    type_w = float(sc.get("type_loss_weight", 0.5))

    def metrics_on(idx, max_n=15000):
        model.eval()
        order = idx[:max_n]
        pol_ce = 0.0
        top1 = top3 = top5 = 0
        ndcg5 = 0.0
        type_correct = 0
        type_ce = 0.0
        total = 0
        cm = np.zeros((NUM_TYPES, NUM_TYPES), dtype=np.int64)
        with torch.no_grad():
            for i in range(0, len(order), batch):
                sel = order[i:i + batch]
                ft = torch.from_numpy(feats[sel]).to(device)
                lt = torch.from_numpy(move_idx[sel]).to(device)
                typ = torch.from_numpy(type_label[sel]).to(device)
                tlogits, plogits = model.forward_features(ft)
                type_ce += float(F.cross_entropy(tlogits, typ, reduction="sum"))
                type_correct += int((tlogits.argmax(-1) == typ).sum())
                for a, b in zip(typ.cpu().numpy(), tlogits.argmax(-1).cpu().numpy()):
                    cm[a, b] += 1
                lbuf, llen = _build_legal_batch(legal_offsets, legal_idx, sel)
                lbuf_t = torch.from_numpy(lbuf).to(device)
                llen_t = torch.from_numpy(llen).to(device)
                tgt_lp, valid = _masked_policy_logprob(plogits, lbuf_t, llen_t, lt)
                pol_ce += float(-tgt_lp.sum())
                # rank of human move among legal moves
                Bn = plogits.shape[0]
                masked = torch.full_like(plogits, -1e9)
                ar = torch.arange(Bn, device=plogits.device).unsqueeze(1)
                safe = torch.where(valid, lbuf_t, torch.zeros_like(lbuf_t))
                masked[ar, safe] = plogits[ar, safe]
                tgt_logit = plogits.gather(1, lt.unsqueeze(1))
                rank = (masked > tgt_logit).sum(1)
                top1 += int((rank == 0).sum())
                top3 += int((rank < 3).sum())
                top5 += int((rank < 5).sum())
                ndcg5 += float(torch.where(rank < 5, 1.0 / torch.log2(rank.float() + 2.0),
                                           torch.zeros_like(rank.float())).sum())
                total += len(sel)
        model.train()
        f1s = []
        for c in range(NUM_TYPES):
            tp = int(cm[c, c])
            fp = int(cm[:, c].sum() - tp)
            fn = int(cm[c, :].sum() - tp)
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        return {
            "n": int(total),
            "policy_ce": pol_ce / max(total, 1),
            "policy_top1": top1 / max(total, 1),
            "policy_top3": top3 / max(total, 1),
            "policy_recall_at_5": top5 / max(total, 1),
            "policy_ndcg_at_5": ndcg5 / max(total, 1),
            "type_ce": type_ce / max(total, 1),
            "type_accuracy": type_correct / max(total, 1),
            "type_macro_f1": float(np.mean(f1s)),
        }

    log = []
    t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(train_idx)
        run_loss = 0.0
        n_batches = 0
        for i in range(0, len(perm), batch):
            sel = perm[i:i + batch]
            if len(sel) < 2:
                continue
            ft = torch.from_numpy(feats[sel]).to(device)
            lt = torch.from_numpy(move_idx[sel]).to(device)
            typ = torch.from_numpy(type_label[sel]).to(device)
            lbuf, llen = _build_legal_batch(legal_offsets, legal_idx, sel)
            lbuf_t = torch.from_numpy(lbuf).to(device)
            llen_t = torch.from_numpy(llen).to(device)
            tlogits, plogits = model.forward_features(ft)
            tgt_lp, _ = _masked_policy_logprob(plogits, lbuf_t, llen_t, lt)
            loss_pol = -tgt_lp.mean()
            loss_type = F.cross_entropy(tlogits, typ)
            loss = pol_w * loss_pol + type_w * loss_type
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += float(loss.item())
            n_batches += 1
        val_m = metrics_on(val_idx)
        log.append({"epoch": ep + 1, "train_loss": run_loss / max(n_batches, 1), "val": val_m})
        print(f"epoch {ep + 1}: loss {run_loss / max(n_batches, 1):.4f} "
              f"val_pol_top1 {val_m['policy_top1']:.3f} val_type_acc "
              f"{val_m['type_accuracy']:.3f}", flush=True)

    val_final = metrics_on(val_idx)
    test_final = metrics_on(test_idx)
    out_dir = sc["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    model_name = sc.get("model_name", "style_net.pt")
    torch.save(model.state_dict(), os.path.join(out_dir, model_name))
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    np.savez(
        os.path.join(out_dir, "style_net.npz"),
        emb=sd["emb.weight"],
        b0=sd["b0"],
        w1=sd["fc1.weight"].T.copy(),
        b1=sd["fc1.bias"],
        w_type=sd["type_head.weight"].T.copy(),
        b_type=sd["type_head.bias"],
        w_pol=sd["pol.weight"].T.copy(),
        b_pol=sd["pol.bias"],
    )
    result = {
        "config": sc,
        "data": str(data_path),
        "seed": seed,
        "device": device,
        "train_positions": int(len(train_idx)),
        "val_positions": int(len(val_idx)),
        "test_positions": int(len(test_idx)),
        "elapsed_sec": time.time() - t0,
        "val": val_final,
        "test": test_final,
        "epochs": log,
        "type_names": TYPE_NAMES,
        "baseline_uniform_policy_ce_note": "uniform over legal moves has CE = mean log(#legal)",
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out_dir, "model_card.json"), "w") as f:
        json.dump({
            "name": "NovaZero StyleNet",
            "task": "human move distribution + position-type classifier",
            "data": str(data_path),
            "architecture": {"emb": [NUM_FEATURES_PADDED, int(sc.get("H", 64))],
                             "policy": NUM_POLICY, "types": TYPE_NAMES},
            "export": "style_net.npz",
        }, f, indent=2)
    return result


class StyleEvaluator:
    """Numpy runtime for the style/condition heads."""

    def __init__(self, npz_path: str):
        z = np.load(npz_path)
        self.emb = z["emb"].astype(np.float32)
        self.b0 = z["b0"].astype(np.float32)
        self.w1 = z["w1"].astype(np.float32)
        self.b1 = z["b1"].astype(np.float32)
        self.w_type = z["w_type"].astype(np.float32)
        self.b_type = z["b_type"].astype(np.float32)
        self.w_pol = z["w_pol"].astype(np.float32)
        self.b_pol = z["b_pol"].astype(np.float32)
        self._cache: dict[int, tuple] = {}

    def forward_features(self, feats: list[int]):
        limit = self.emb.shape[0] - 1
        valid = [f for f in feats if 0 <= f < limit]
        z = (self.emb[valid].sum(axis=0) if valid else np.zeros(self.b0.shape, dtype=np.float32)) + self.b0
        np.clip(z, 0.0, 1.0, out=z)
        h = z @ self.w1 + self.b1
        np.clip(h, 0.0, 1.0, out=h)
        type_logits = h @ self.w_type + self.b_type
        type_probs = _softmax(type_logits)
        pol_logits = h @ self.w_pol + self.b_pol
        return type_probs, pol_logits

    def _forward_board(self, bd: B.Board):
        key = bd.zobrist()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        out = self.forward_features(extract_features(bd))
        if len(self._cache) > 50000:
            self._cache.clear()
        self._cache[key] = out
        return out

    def position_type(self, bd: B.Board):
        probs, _ = self._forward_board(bd)
        idx = int(np.argmax(probs))
        return idx, TYPE_NAMES[idx], probs.copy()

    def human_policy(self, bd: B.Board) -> dict[int, float]:
        _, logits = self._forward_board(bd)
        pmap = legal_policy_map(bd)
        vals = np.array([logits[i] for i in pmap], dtype=np.float64)
        vals -= vals.max()
        p = np.exp(vals)
        p /= p.sum()
        return {m: float(pr) for (_, m), pr in zip(sorted(pmap.items()), p)}

    def policy_probs_by_index(self, bd: B.Board):
        """Return (policy_indices, normalized probs over legal moves) sorted by index."""
        _, logits = self._forward_board(bd)
        pmap = legal_policy_map(bd)
        indices = sorted(pmap)
        vals = np.array([logits[i] for i in indices], dtype=np.float64)
        vals -= vals.max()
        p = np.exp(vals)
        p /= p.sum()
        return indices, p


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase3_style.yaml")
    args = ap.parse_args()
    res = train(args.config)
    print(json.dumps({"val": res["val"], "test": res["test"]}, indent=2))


if __name__ == "__main__":
    main()
