"""Build a StyleNet dataset from the verified GM-vs-GM broadcast v2 splits.

Uses the same v1 feature space, legal-move encoding and rule-based position-type labels
as novazero.human_data / novazero.style so the Phase 3 StyleNet and the GM StyleNet are
directly comparable. Output is one NPZ with split_id 0/1/2 and a provenance manifest.

Usage: python3 -m novazero.phase6_style_data --config configs/phase6_style_gm_data.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from . import board as B
from .encoding import legal_policy_map
from .features import extract_features
from .phase5_eval import _fen
from .style import type_label_board


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(config: dict) -> dict:
    t0 = time.time()
    src = Path(config["source_dir"])
    rows_feats, rows_move, rows_type, rows_split, rows_game = [], [], [], [], []
    legal_offsets = [0]
    legal_idx: list[int] = []
    split_map = {"train": 0, "val": 1, "test": 2}
    per_split = {}
    for split, sid in split_map.items():
        z = np.load(src / f"{split}.npz")
        fens, pol_idx, pol_prob = z["fens"], z["pol_idx"], z["pol_prob"]
        game_hash = z["game_hash"]
        count = 0
        for i in range(len(fens)):
            bd = B.Board(_fen(fens[i]))
            feats = extract_features(bd)
            if len(feats) >= 32:
                continue
            idx = sorted(legal_policy_map(bd))
            target = int(pol_idx[i, int(np.argmax(pol_prob[i]))])
            if target not in idx:
                continue
            rows_feats.append(feats + [40960] * (32 - len(feats)))
            rows_move.append(target)
            rows_type.append(type_label_board(bd))
            rows_split.append(sid)
            rows_game.append(int(game_hash[i]))
            legal_idx.extend(idx)
            legal_offsets.append(len(legal_idx))
            count += 1
            if count % 20000 == 0:
                print(f"{split}: {count}", flush=True)
        per_split[split] = count
        print(f"{split}: {count} positions", flush=True)

    out_path = Path(config["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        feats=np.asarray(rows_feats, dtype=np.int32),
        move_idx=np.asarray(rows_move, dtype=np.int32),
        legal_offsets=np.asarray(legal_offsets, dtype=np.int64),
        legal_idx=np.asarray(legal_idx, dtype=np.int32),
        type_label=np.asarray(rows_type, dtype=np.int8),
        split_id=np.asarray(rows_split, dtype=np.int8),
        game_hash=np.asarray(rows_game, dtype=np.uint64),
    )
    manifest = {
        "revision": config.get("revision", "nova-gm-style-v1"),
        "source_dir": str(src),
        "source_manifest_sha256": _sha256(src / "manifest.json"),
        "output": str(out_path),
        "output_sha256": _sha256(out_path),
        "splits": per_split,
        "total": int(len(rows_move)),
        "feature_space": "v1 (extract_features, 32 slots padded, PAD=40960)",
        "label_space": "rule-based position type + played GM move policy index",
        "elapsed_sec": time.time() - t0,
        "leakage_note": "rows inherit the game-disjoint split of nova-gm-broadcast-v2; "
                        "verified disjoint games/players/positions in its manifest",
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


def eval_style(npz_model: str, data_path: str, batch: int = 1024) -> dict:
    import torch
    import torch.nn.functional as F

    from .style import StyleNet, _build_legal_batch, _masked_policy_logprob

    model = StyleNet.build(
        H=np.load(npz_model)["emb"].shape[1],
        H2=np.load(npz_model)["b0"].shape[0],
    )
    torch_model = model
    sd = np.load(npz_model)
    state = torch_model.state_dict()
    state["emb.weight"].copy_(torch.from_numpy(sd["emb"].astype(np.float32)))
    state["b0"].copy_(torch.from_numpy(sd["b0"].astype(np.float32)))
    state["fc1.weight"].copy_(torch.from_numpy(sd["w1"].T.astype(np.float32)))
    state["fc1.bias"].copy_(torch.from_numpy(sd["b1"].astype(np.float32)))
    state["type_head.weight"].copy_(torch.from_numpy(sd["w_type"].T.astype(np.float32)))
    state["type_head.bias"].copy_(torch.from_numpy(sd["b_type"].astype(np.float32)))
    state["pol.weight"].copy_(torch.from_numpy(sd["w_pol"].T.astype(np.float32)))
    state["pol.bias"].copy_(torch.from_numpy(sd["b_pol"].astype(np.float32)))
    torch_model.load_state_dict(state)
    torch_model.eval()

    data = np.load(data_path)
    out = {}
    with torch.no_grad():
        for split_name, sid in (("val", 1), ("test", 2)):
            sel = np.where(data["split_id"] == sid)[0]
            if len(sel) == 0:
                continue
            pol_ce = 0.0
            top1 = top3 = top5 = 0
            type_ok = 0
            for i in range(0, len(sel), batch):
                s = sel[i:i + batch]
                ft = torch.from_numpy(data["feats"][s].astype(np.int64))
                lt = torch.from_numpy(data["move_idx"][s].astype(np.int64))
                typ = torch.from_numpy(data["type_label"][s].astype(np.int64))
                tlogits, plogits = torch_model.forward_features(ft)
                type_ok += int((tlogits.argmax(-1) == typ).sum())
                lbuf, llen = _build_legal_batch(data["legal_offsets"], data["legal_idx"], s)
                lbuf_t = torch.from_numpy(lbuf)
                llen_t = torch.from_numpy(llen)
                tgt_lp, valid = _masked_policy_logprob(plogits, lbuf_t, llen_t, lt)
                pol_ce += float(-tgt_lp.sum())
                safe = torch.where(valid, lbuf_t, torch.zeros_like(lbuf_t))
                masked = torch.full_like(plogits, -1e9)
                ar = torch.arange(plogits.shape[0]).unsqueeze(1)
                masked[ar, safe] = plogits[ar, safe]
                tgt = plogits.gather(1, lt.unsqueeze(1))
                rank = (masked > tgt).sum(1)
                top1 += int((rank == 0).sum())
                top3 += int((rank < 3).sum())
                top5 += int((rank < 5).sum())
            n = len(sel)
            out[split_name] = {
                "n": int(n),
                "policy_ce": pol_ce / n,
                "policy_top1": top1 / n,
                "policy_top3": top3 / n,
                "policy_top5": top5 / n,
                "type_accuracy": type_ok / n,
            }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    manifest = build(cfg)
    print(json.dumps({k: v for k, v in manifest.items() if k != "config"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
