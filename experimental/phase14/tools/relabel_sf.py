"""NovaZero Phase 14: config-driven Stockfish relabeling with WDL and resumable chunks.

Each chunk is written atomically to a chunk directory; rerunning resumes from the
existing chunks. A merged .npz is written once all chunks are present.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_ENGINE = None
_CFG = None


def _init_worker(cfg: dict):
    global _ENGINE, _CFG
    _CFG = cfg
    opts = {"Threads": cfg["threads_per_worker"], "Hash": cfg["hash_mb"]}
    if cfg.get("show_wdl", True):
        opts["UCI_ShowWDL"] = True
    for attempt in range(5):
        try:
            _ENGINE = chess.engine.SimpleEngine.popen_uci(str(ROOT / cfg["binary"]), timeout=180.0)
            _ENGINE.configure(opts)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))


def _label_chunk(task: dict) -> dict:
    fens = task["fens"]
    depth = task["depth"]
    clip = _CFG["clip_cp"]
    n = len(fens)
    cp = np.zeros(n, dtype=np.int16)
    wdl = np.zeros((n, 3), dtype=np.int16)
    bad = np.zeros(n, dtype=np.int8)
    errors = 0
    last_error = None
    for i, fen in enumerate(fens):
        try:
            board = chess.Board(str(fen))
            if board.is_game_over():
                # Terminal positions have exact labels: checkmate is a loss for the side
                # to move; stalemate and dead draws are draws. They are not labeling errors.
                if board.is_checkmate():
                    cp[i] = -clip
                    wdl[i] = [0, 0, 1000]
                else:
                    cp[i] = 0
                    wdl[i] = [0, 1000, 0]
                continue
            infos = _ENGINE.analyse(board, chess.engine.Limit(depth=depth), info=chess.engine.INFO_ALL)
            info = infos[-1] if isinstance(infos, list) else infos
            sc = info["score"].pov(board.turn)
            v = sc.score(mate_score=clip)
            if v is None:
                v = 0
            v = max(-clip, min(clip, int(v)))
            cp[i] = v
            w = info.get("wdl")
            if w is not None:
                # python-chess Wdl values are already per-mille (sum to 1000).
                p = w.pov(board.turn)
                vals = [int(round(p.wins)), int(round(p.draws)), int(round(p.losses))]
                vals[1] += 1000 - sum(vals)
                if min(vals) < 0 or max(vals) > 1000:
                    raise ValueError(f"unexpected WDL values {vals}")
            else:
                # Fallback logistic from cp if WDL is unavailable.
                p_win = 1.0 / (1.0 + np.exp(-v / 250.0))
                dw = int(p_win * 1000)
                vals = [dw, 1000 - dw, 0]
            wdl[i] = vals
        except Exception as exc:
            errors += 1
            last_error = exc
            bad[i] = 1
            cp[i] = 0
            wdl[i] = [0, 1000, 0]
    if errors > max(5, n // 50):
        raise RuntimeError(f"labeling failed on {errors}/{n} positions: {last_error!r}")
    return {"start": task["start"], "cp": cp, "wdl": wdl, "bad": bad}


def label_dataset(cfg: dict, spec: dict, workers: int) -> dict:
    t = cfg["teacher"]
    src = ROOT / spec["source"]
    out = ROOT / spec["out"]
    chunk_dir = out.parent / (out.stem + "_chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(src, allow_pickle=True)
    fens = d["fens"]
    n = len(fens)
    cs = int(t["chunk_size"])
    starts = list(range(0, n, cs))
    t0 = time.time()
    pending = []
    for s in starts:
        cp_path = chunk_dir / f"chunk_{s:08d}.done.json"
        if not cp_path.exists():
            pending.append(s)
    print(f"[{spec['name']}] n={n} chunks={len(starts)} pending={len(pending)} depth={spec['depth']}",
          flush=True)
    if pending:
        tasks = [{"start": s, "fens": [str(x) for x in fens[s:s + cs]], "depth": int(spec["depth"])}
                 for s in pending]
        with mp.Pool(processes=workers, initializer=_init_worker, initargs=(t,)) as pool:
            done = 0
            for res in pool.imap_unordered(_label_chunk, tasks):
                s = res["start"]
                tmp = chunk_dir / f"chunk_{s:08d}.tmp.npz"
                np.savez(tmp, cp=res["cp"], wdl=res["wdl"], bad=res["bad"], start=np.array([s]))
                final = chunk_dir / f"chunk_{s:08d}.npz"
                os.replace(tmp, final)
                (chunk_dir / f"chunk_{s:08d}.done.json").write_text(
                    json.dumps({"start": s, "bad": int(res["bad"].sum())}))
                done += 1
                if done % 20 == 0 or done == len(pending):
                    el = time.time() - t0
                    rate = done * cs / max(el, 1e-6)
                    remaining = (len(pending) - done) * cs / max(rate, 1e-6)
                    print(f"[{spec['name']}] {done}/{len(pending)} chunks, {rate:.1f} pos/s, "
                          f"eta {remaining/60:.1f} min", flush=True)
    # Merge.
    cp_all = np.zeros(n, dtype=np.int16)
    wdl_all = np.zeros((n, 3), dtype=np.int16)
    bad_all = np.zeros(n, dtype=np.int8)
    for s in starts:
        z = np.load(chunk_dir / f"chunk_{s:08d}.npz")
        k = len(z["cp"])
        cp_all[s:s + k] = z["cp"]
        wdl_all[s:s + k] = z["wdl"]
        bad_all[s:s + k] = z["bad"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.parent / (out.stem + ".tmp.npz")
    np.savez(tmp_out, fens=fens, cp=cp_all, wdl=wdl_all, phase=d["phase"], bad=bad_all)
    os.replace(tmp_out, out)
    manifest = {
        "name": spec["name"], "source": spec["source"], "source_sha256": sha256_file(src),
        "out": spec["out"], "out_sha256": sha256_file(out), "rows": int(n),
        "cp_sha256": hashlib.sha256(cp_all.tobytes()).hexdigest(),
        "depth": int(spec["depth"]), "teacher": t,
        "bad_positions": int(bad_all.sum()), "cp_mean": float(cp_all.mean()),
        "cp_std": float(cp_all.std()), "elapsed_s": round(time.time() - t0, 1),
    }
    (out.parent / (out.stem + "_manifest.json")).write_text(json.dumps(manifest, indent=1))
    print(f"[{spec['name']}] merged -> {spec['out']} bad={int(bad_all.sum())}", flush=True)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default=None, help="comma-separated dataset names")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    only = set(args.only.split(",")) if args.only else None
    workers = args.workers or int(cfg["teacher"]["workers"])
    for spec in cfg["datasets"]:
        if only and spec["name"] not in only:
            continue
        label_dataset(cfg, spec, workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
