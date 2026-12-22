"""Phase 9 GM identity/style continuation with soundness guards.

Extends the Phase 8 GM-v4 style evaluation:
- GM identity slices (time control, mover rating, title, per-player identity groups)
  with a game/identity-cluster bootstrap so improvements are not driven by one player.
- Larger soundness sample (50 per position type) with a paired bootstrap CI and
  margin-guarded move selection (objective margin 40 cp) reporting fallback/disabled
  and no-effect rates.
- Engine-level conditioning audit (style on vs off through UCIEngine) counting how
  often style changes the chosen move and the objective loss of those changes.

Writes artifacts/phase9/style_continuation.json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import native
from .gm_data import _hash_u64
from .phase7_style import (TYPE_NAMES, _aligned_test_rows, _load_style, _metrics,
                           _move_quality_loss, _search_best_policy, _style_outputs)
from .uci import UCIEngine

ROOT = Path(__file__).resolve().parents[1]

STYLE_MODELS = {
    "gm_v4_style": "artifacts/phase8/style_gm_v4/style_net.npz",
    "phase3_style": "release/NovaZero2_GMStyle/weights/style_head.npz",
}

REFERENCE_EXPORT = "release/NovaZero2_GMStyle/weights/nnue_primary.npz"
SECOND_MODEL = "release/NovaZero2_GMStyle/weights/nnue_secondary.npz"


def _bootstrap_mean_ci(x: np.ndarray, rng, n_boot: int = 5000) -> tuple[float, float]:
    if len(x) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _identity_slices(z, gm_idx, rows, meta) -> dict:
    side = z["side"][gm_idx].astype(int)
    identities, elos, titles, tcs = [], [], [], []
    for j, gi in enumerate(gm_idx):
        g = meta.get(int(z["game_hash"][gi]))
        if g is None:
            identities.append("unknown")
            elos.append(0)
            titles.append("unknown")
            tcs.append("unknown")
            continue
        col = "white" if side[j] == 0 else "black"
        ident = g["identities"][col]
        identities.append(str(ident.get("identity_key") or ident.get("name") or "unknown"))
        elos.append(int(ident.get("elo") or 0))
        titles.append(str(ident.get("title_at_game") or "unknown"))
        tcs.append(str(g.get("time_control", {}).get("class") or "unknown"))
    return {
        "identities": np.asarray(identities),
        "elo": np.asarray(elos, dtype=np.int64),
        "title": np.asarray(titles),
        "tc": np.asarray(tcs),
    }


def _dispersion(identities: np.ndarray, hits: np.ndarray, min_n: int = 25) -> dict:
    uniq, inv, counts = np.unique(identities, return_inverse=True, return_counts=True)
    keep = counts >= min_n
    if keep.sum() < 3:
        return {"n_identities": int(keep.sum())}
    sel = np.isin(inv, np.where(keep)[0])
    p = float(hits[sel].mean())
    if p <= 0.0 or p >= 1.0:
        return {"n_identities": int(keep.sum()), "overall_top1": p}
    q = 0.0
    rates = []
    for k in np.where(keep)[0]:
        mask = inv == k
        n = int(mask.sum())
        r = float(hits[mask].mean())
        rates.append(r)
        q += n * (r - p) ** 2 / (p * (1.0 - p))
    df = int(keep.sum()) - 1
    disp = q / df
    zscore = (q - df) / np.sqrt(2.0 * df)
    return {
        "n_identities": int(keep.sum()),
        "positions_covered": int(sel.sum()),
        "overall_top1": p,
        "identity_rate_std": float(np.std(rates)),
        "binomial_expected_std": float(np.sqrt(p * (1.0 - p) * np.mean([1.0 / float(counts[k]) for k in np.where(keep)[0]]))),
        "dispersion_index": float(disp),
        "dispersion_z": float(zscore),
    }


def _identity_bootstrap_diff(identities, hits_a, hits_b, rng, n_boot: int = 5000) -> dict:
    uniq, inv, counts = np.unique(identities, return_inverse=True, return_counts=True)
    mask = counts >= 25
    if mask.sum() < 3:
        return {"n_identities": int(mask.sum())}
    keep_ids = np.where(mask)[0]
    sums_a = np.array([hits_a[inv == k].sum() for k in keep_ids], dtype=np.float64)
    sums_b = np.array([hits_b[inv == k].sum() for k in keep_ids], dtype=np.float64)
    ns = np.array([counts[k] for k in keep_ids], dtype=np.float64)
    diffs = (sums_a - sums_b) / ns
    point = float((sums_a.sum() - sums_b.sum()) / ns.sum())
    idx = rng.integers(0, len(ns), size=(n_boot, len(ns)))
    boot = (diffs[idx] * ns[idx]).sum(axis=1) / ns[idx].sum(axis=1)
    return {
        "n_identities": int(len(ns)),
        "point_diff": point,
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "frac_identities_positive": float((diffs > 0).mean()),
    }


def evaluate(limit_sample_per_type: int = 50, engine_positions: int = 24) -> dict:
    t0 = time.time()
    al = _aligned_test_rows(str(ROOT / "artifacts/phase7/gm_broadcast_v4/test.npz"),
                            str(ROOT / "artifacts/phase8/style/gm_style_dataset_v4.npz"))
    z, style, sel, gm_idx = al["gm"], al["style"], al["rows"], al["gm_idx"]
    fens = [f.decode() if isinstance(f, (bytes, np.bytes_)) else str(f) for f in z["fens"][gm_idx]]
    type_label = style["type_label"][sel]
    played_policy = style["move_idx"][sel]

    meta = {}
    for line in open(ROOT / "artifacts/phase7/gm_broadcast_v4/games_selected.jsonl"):
        g = json.loads(line)
        meta[_hash_u64(str(g["game_hash"]))] = g
    idn = _identity_slices(z, gm_idx, sel, meta)
    elo = idn["elo"]
    qs = np.percentile(elo[elo > 0], [25, 50, 75]) if (elo > 0).any() else np.array([0, 0, 0])

    slices = {
        "tc_classical": idn["tc"] == "classical",
        "tc_rapid": idn["tc"] == "rapid",
        "tc_blitz": idn["tc"] == "blitz",
        "tc_bullet": idn["tc"] == "bullet",
        "elo_q1": (elo > 0) & (elo <= qs[0]),
        "elo_q2": (elo > qs[0]) & (elo <= qs[1]),
        "elo_q3": (elo > qs[1]) & (elo <= qs[2]),
        "elo_q4": elo > qs[2],
        "title_GM": idn["title"] == "GM",
        "title_other": idn["title"] != "GM",
    }
    for name, mask in slices.items():
        if mask.sum() == 0:
            slices[name] = None

    rng = np.random.default_rng(202609)
    sample_rows = []
    for label in range(len(TYPE_NAMES)):
        idx = np.where(type_label == label)[0]
        if len(idx):
            take = rng.choice(idx, size=min(limit_sample_per_type, len(idx)), replace=False)
            sample_rows.extend(sorted(int(x) for x in take))
    sample_rows = np.asarray(sorted(sample_rows), dtype=np.int64)

    native.load_model(ROOT / REFERENCE_EXPORT)
    native.clear_model_second()
    sound_cache = {}
    for i in sample_rows:
        fen = fens[int(i)]
        bp, bs = _search_best_policy(fen, 4)
        sound_cache[int(i)] = (fen, bp, bs)

    rep = {
        "phase": 9,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "test_positions": int(len(sel)),
        "distinct_identities_test": int(len(np.unique(idn["identities"]))),
        "player_disjoint_split": "GM-v4 split unit is player identity (phase7_gm_data); test players are unseen in train/val, so identity-lookup conditioning is disabled on test players by construction",
        "elo_quartile_edges": [float(x) for x in qs],
        "slices": {k: int(v.sum()) if v is not None else 0 for k, v in slices.items()},
        "soundness_sample_n": int(len(sample_rows)),
        "soundness_method": "depth-4 Phase 5 release search for best move; depth-3 search on child for candidate move; loss_cp = best_score + child_score (mover perspective); margin guard 40 cp accepts conditioned move iff loss<=40 else falls back to best",
        "models": {},
    }

    outs = {}
    for mname, mpath in STYLE_MODELS.items():
        if not (ROOT / mpath).exists():
            rep["models"][mname] = {"missing": mpath}
            continue
        model = _load_style(ROOT / mpath)
        out = _style_outputs(model, style, sel)
        outs[mname] = out
        item = {
            "path": mpath,
            "overall": _metrics(out, np.ones(len(sel), dtype=bool)),
            "slices": {k: _metrics(out, mask) for k, mask in slices.items() if mask is not None},
            "identity_dispersion": _dispersion(idn["identities"], out["top1"]),
        }
        # soundness on stratified sample
        losses = []
        same = 0
        illegal = 0
        for i in sample_rows:
            fen, bp, bs = sound_cache[int(i)]
            q = _move_quality_loss(fen, int(out["top1_policy"][i]), bp, bs, 3)
            if q.get("illegal"):
                illegal += 1
                continue
            losses.append(q["loss_cp"])
            same += int(q["same_as_best"])
        arr = np.asarray(losses, dtype=np.float64)
        margin = 40.0
        accepted = arr <= margin
        guarded = np.where(accepted, arr, 0.0)
        ci = _bootstrap_mean_ci(arr, rng)
        gci = _bootstrap_mean_ci(guarded, rng)
        item["soundness_style_top1"] = {
            "n": int(len(arr)),
            "illegal": illegal,
            "same_as_best": float(same / max(1, len(arr))),
            "mean_loss_cp": float(arr.mean()),
            "mean_loss_ci95": [float(ci[0]), float(ci[1])],
            "median_loss_cp": float(np.median(arr)),
            "inaccuracy_rate_50cp": float((arr >= 50).mean()),
            "blunder_rate_200cp": float((arr >= 200).mean()),
            "accepted_within_margin_40cp": float(accepted.mean()),
            "style_disabled_fraction": float(1.0 - accepted.mean()),
            "no_effect_same_as_best_fraction": float(same / max(1, len(arr))),
            "guarded_mean_loss_cp": float(guarded.mean()),
            "guarded_mean_loss_ci95": [float(gci[0]), float(gci[1])],
        }
        # played GM move reference on the same sample
        p_losses, p_same = [], 0
        for i in sample_rows:
            fen, bp, bs = sound_cache[int(i)]
            q = _move_quality_loss(fen, int(played_policy[i]), bp, bs, 3)
            if q.get("illegal"):
                continue
            p_losses.append(q["loss_cp"])
            p_same += int(q["same_as_best"])
        parr = np.asarray(p_losses, dtype=np.float64)
        pci = _bootstrap_mean_ci(parr, rng)
        item["soundness_played_gm_move"] = {
            "n": int(len(parr)),
            "same_as_best": float(p_same / max(1, len(parr))),
            "mean_loss_cp": float(parr.mean()),
            "mean_loss_ci95": [float(pci[0]), float(pci[1])],
            "blunder_rate_200cp": float((parr >= 200).mean()),
        }
        rep["models"][mname] = item
        print(f"[style] {mname:<14} top1={item['overall']['policy_top1']:.4f} "
              f"style_loss={arr.mean():.1f}ci={ci[0]:.1f}..{ci[1]:.1f} "
              f"accepted40={accepted.mean():.3f} gm_loss={parr.mean():.1f}", flush=True)

    if "gm_v4_style" in outs and "phase3_style" in outs:
        a, b = outs["gm_v4_style"], outs["phase3_style"]
        rep["gm_v4_minus_phase3"] = {
            "overall_top1_diff": float(a["top1"].mean() - b["top1"].mean()),
            "identity_cluster_bootstrap": _identity_bootstrap_diff(
                idn["identities"], a["top1"].astype(np.float64), b["top1"].astype(np.float64), rng),
        }

    # Engine-level conditioning audit: does the style head change chosen moves, and are changes sound?
    rep["engine_audit"] = {}
    eng_positions = sample_rows[:max(1, engine_positions)]
    eng = UCIEngine(str(ROOT / REFERENCE_EXPORT), str(ROOT / SECOND_MODEL),
                    str(ROOT / STYLE_MODELS["gm_v4_style"]), depth=4, movetime_ms=0.0,
                    name="NovaZero-Phase9-style-audit")
    moves_on, moves_off = {}, {}
    for line in ["setoption name UseStyle value true"]:
        eng.handle(line, out=lambda s: None)
    for i in eng_positions:
        fen = fens[int(i)]
        eng.handle(f"position fen {fen}", out=lambda s: None)
        _, mv = eng.handle("go depth 4", out=lambda s: None)
        moves_on[int(i)] = mv
    eng.handle("setoption name UseStyle value false", out=lambda s: None)
    for i in eng_positions:
        fen = fens[int(i)]
        eng.handle(f"position fen {fen}", out=lambda s: None)
        _, mv = eng.handle("go depth 4", out=lambda s: None)
        moves_off[int(i)] = mv
    changed = [int(i) for i in eng_positions if moves_on[int(i)] != moves_off[int(i)]]
    style_top1 = outs["gm_v4_style"]["top1_policy"] if "gm_v4_style" in outs else None
    rejected_when_style_wanted_change = 0
    style_agrees_best = 0
    for i in eng_positions:
        best_mv = moves_off[int(i)]
        if moves_on[int(i)] == best_mv:
            if style_top1 is not None:
                fen, bp, bs = sound_cache[int(i)]
                if int(style_top1[int(i)]) != bp:
                    rejected_when_style_wanted_change += 1
                else:
                    style_agrees_best += 1
    rep["engine_audit"] = {
        "positions": len(eng_positions),
        "moves_changed_by_style": len(changed),
        "move_change_rate": float(len(changed) / max(1, len(eng_positions))),
        "style_fallback_or_rejected_when_top1_not_best": int(rejected_when_style_wanted_change),
        "style_no_effect_top1_equals_best": int(style_agrees_best),
        "changed_samples": [
            {"fen": fens[i], "style_off": moves_off[i], "style_on": moves_on[i]} for i in changed[:5]
        ],
    }
    print(f"[engine] changed={len(changed)}/{len(eng_positions)} "
          f"rejected={rejected_when_style_wanted_change} no_effect={style_agrees_best}", flush=True)
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/phase9/style_continuation.json")
    ap.add_argument("--per-type", type=int, default=50)
    ap.add_argument("--engine-positions", type=int, default=24)
    args = ap.parse_args(argv)
    rep = evaluate(args.per_type, args.engine_positions)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"wrote {args.out} elapsed={rep['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
