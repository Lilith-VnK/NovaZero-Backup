"""ctypes wrapper around the native C++ NovaZero library (native/libnovazero.so)."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = ROOT / "native"
SO_PATH = NATIVE_DIR / "libnovazero.so"
_DEP_FILES = ("api.cpp", "board.hpp", "nnue.hpp", "search.hpp", "mcts.hpp", "Makefile")

_lib = None
_WEIGHTS = None
_WEIGHTS2 = None


class NZSearchConfig(ctypes.Structure):
    _fields_ = [
        ("max_depth", ctypes.c_int),
        ("time_limit", ctypes.c_double),
        ("node_limit", ctypes.c_ulonglong),
        ("tt_bits", ctypes.c_int),
        ("policy_ordering", ctypes.c_int),
        ("policy_max_ply", ctypes.c_int),
        ("policy_topk", ctypes.c_int),
        ("policy_prune_min_depth", ctypes.c_int),
        ("policy_prune_max_ply", ctypes.c_int),
        ("policy_order_weight", ctypes.c_float),
        ("uncertainty_ext", ctypes.c_int),
        ("entropy_thresh", ctypes.c_float),
        ("uncertainty_max_ext", ctypes.c_int),
        ("uncertainty_max_ply", ctypes.c_int),
        ("verify_enabled", ctypes.c_int),
        ("verify_extra_depth", ctypes.c_int),
        ("verify_entropy_thresh", ctypes.c_float),
        ("verify_disagreement_thresh", ctypes.c_float),
        ("refine_root_moves", ctypes.c_int),
        ("root_refine_margin", ctypes.c_int),
        ("use_lmr", ctypes.c_int),
        ("check_extension", ctypes.c_int),
    ]


class NZSearchOutput(ctypes.Structure):
    _fields_ = [
        ("best_move", ctypes.c_int),
        ("score", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("verify_extra", ctypes.c_int),
        ("elapsed", ctypes.c_double),
        ("nodes", ctypes.c_ulonglong),
        ("n_root", ctypes.c_int),
        ("root_entropy", ctypes.c_float),
        ("root_disagreement", ctypes.c_float),
        ("root_uncertainty", ctypes.c_float),
        ("root_moves", ctypes.c_int * 256),
        ("root_scores", ctypes.c_int * 256),
    ]


SEARCH_DEFAULTS = {
    "max_depth": 64,
    "time_limit": 0.0,
    "node_limit": 0,
    "tt_bits": 18,
    "policy_ordering": False,
    "policy_max_ply": 24,
    "policy_topk": 0,
    "policy_prune_min_depth": 3,
    "policy_prune_max_ply": 12,
    "policy_order_weight": 1.0,
    "uncertainty_ext": False,
    "entropy_thresh": 0.55,
    "uncertainty_max_ext": 1,
    "uncertainty_max_ply": 40,
    "verify_enabled": False,
    "verify_extra_depth": 2,
    "verify_entropy_thresh": 0.6,
    "verify_disagreement_thresh": 0.05,
    "refine_root_moves": 0,
    "root_refine_margin": 150,
    "use_lmr": True,
    "check_extension": False,
}


def build_if_needed(force: bool = False) -> Path:
    if force or not SO_PATH.exists() or any(
        (NATIVE_DIR / f).exists() and (NATIVE_DIR / f).stat().st_mtime > SO_PATH.stat().st_mtime
        for f in _DEP_FILES
    ):
        subprocess.run(["make", "-C", str(NATIVE_DIR)], check=True)
    return SO_PATH


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        build_if_needed()
        _lib = ctypes.CDLL(str(SO_PATH))
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int)
        _lib.nz_init_nnue.argtypes = [fp] * 8 + [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _lib.nz_init_nnue.restype = ctypes.c_int
        _lib.nz_init_wdl_experts.argtypes = [ctypes.POINTER(fp), ctypes.POINTER(fp), ctypes.c_int]
        _lib.nz_init_wdl_experts.restype = ctypes.c_int
        _lib.nz_init_wdl_gate.argtypes = [fp, fp, fp, ctypes.c_float, ctypes.c_int]
        _lib.nz_init_wdl_gate.restype = ctypes.c_int
        _lib.nz_perft.argtypes = [ctypes.c_char_p, ctypes.c_int]
        _lib.nz_perft.restype = ctypes.c_ulonglong
        _lib.nz_legal_moves.argtypes = [ctypes.c_char_p, ip]
        _lib.nz_legal_moves.restype = ctypes.c_int
        _lib.nz_eval_fen.argtypes = [ctypes.c_char_p, fp, fp]
        _lib.nz_eval_fen.restype = ctypes.c_int
        _lib.nz_policy_logits_fen.argtypes = [ctypes.c_char_p, ip, ctypes.c_int, fp]
        _lib.nz_policy_logits_fen.restype = ctypes.c_int
        _lib.nz_search_fen.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_double, ctypes.c_ulonglong, ctypes.c_int,
            ip, ip, ip, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_ulonglong),
        ]
        _lib.nz_search_fen.restype = ctypes.c_int
        _lib.nz_selfplay.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_ulonglong,
            ctypes.c_int, ctypes.c_char_p,
        ]
        _lib.nz_selfplay.restype = ctypes.c_int
        _lib.nz_acc_selftest.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_ulonglong]
        _lib.nz_acc_selftest.restype = ctypes.c_double
        _lib.nz_init_nnue_second.argtypes = [fp] * 8 + [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _lib.nz_init_nnue_second.restype = ctypes.c_int
        _lib.nz_clear_nnue_second.argtypes = []
        _lib.nz_clear_nnue_second.restype = ctypes.c_int
        _lib.nz_eval_fen_second.argtypes = [ctypes.c_char_p, fp, fp]
        _lib.nz_eval_fen_second.restype = ctypes.c_int
        _lib.nz_uncertainty_fen.argtypes = [ctypes.c_char_p, fp, fp, fp]
        _lib.nz_uncertainty_fen.restype = ctypes.c_int
        _lib.nz_search_ex.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(NZSearchConfig), ctypes.POINTER(NZSearchOutput),
        ]
        _lib.nz_search_ex.restype = ctypes.c_int
        _lib.nz_gumbel_search.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_float, ctypes.c_ulonglong, ip, ip, ip, fp, fp, fp, fp, ip,
        ]
        _lib.nz_gumbel_search.restype = ctypes.c_int
    return _lib


def _fptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def load_model(npz_path) -> dict:
    """Copy exported model weights into the native library. Returns shapes."""
    global _WEIGHTS
    data = np.load(npz_path)
    emb = np.ascontiguousarray(data["emb"], dtype=np.float32)
    b0 = np.ascontiguousarray(data["b0"], dtype=np.float32)
    w1 = np.ascontiguousarray(data["w1"], dtype=np.float32)
    b1 = np.ascontiguousarray(data["b1"], dtype=np.float32)
    # Expert exports (Phase 9) carry only w_wdl_<e>/b_wdl_<e>; expert 0 seeds the base head.
    if "w_wdl" in data.files:
        w_wdl = np.ascontiguousarray(data["w_wdl"], dtype=np.float32)
        b_wdl = np.ascontiguousarray(data["b_wdl"], dtype=np.float32)
    else:
        w_wdl = np.ascontiguousarray(data["w_wdl_0"], dtype=np.float32)
        b_wdl = np.ascontiguousarray(data["b_wdl_0"], dtype=np.float32)
    w_pol = np.ascontiguousarray(data["w_pol"], dtype=np.float32)
    b_pol = np.ascontiguousarray(data["b_pol"], dtype=np.float32)
    H = emb.shape[1]
    H2 = b1.shape[0]
    assert emb.shape in ((40961, H), (41601, H)), emb.shape
    assert b0.shape == (H,)
    assert w1.shape == (H, H2), w1.shape
    assert w_wdl.shape == (H2, 3)
    assert w_pol.shape == (H2, 1858), w_pol.shape
    assert b_pol.shape == (1858,)
    rc = lib().nz_init_nnue(
        _fptr(emb), _fptr(b0), _fptr(w1), _fptr(b1), _fptr(w_wdl), _fptr(b_wdl),
        _fptr(w_pol), _fptr(b_pol), H, H2, emb.shape[0],
    )
    if rc != 0:
        raise RuntimeError(f"nz_init_nnue failed: {rc}")
    # Phase 9: optional material-conditioned WDL expert heads.
    experts = []
    e = 0
    while f"w_wdl_{e}" in data.files:
        experts.append((
            np.ascontiguousarray(data[f"w_wdl_{e}"], dtype=np.float32),
            np.ascontiguousarray(data[f"b_wdl_{e}"], dtype=np.float32),
        ))
        e += 1
    if experts:
        w_arr_t = (ctypes.POINTER(ctypes.c_float) * len(experts))()
        b_arr_t = (ctypes.POINTER(ctypes.c_float) * len(experts))()
        keep = []
        for i, (w_arr, b_arr) in enumerate(experts):
            keep.append((w_arr, b_arr))
            w_arr_t[i] = _fptr(w_arr)
            b_arr_t[i] = _fptr(b_arr)
        rc = lib().nz_init_wdl_experts(w_arr_t, b_arr_t, len(experts))
        if rc != 0:
            raise RuntimeError(f"nz_init_wdl_experts failed: {rc}")
    gated = "w_gate_0" in data.files and len(experts) >= 2
    gate_arrays = None
    if gated:
        gw0 = np.ascontiguousarray(data["w_gate_0"][:, 0], dtype=np.float32)
        gb0 = np.ascontiguousarray(data["b_gate_0"], dtype=np.float32)
        gw2 = np.ascontiguousarray(data["w_gate_2"][0], dtype=np.float32)
        gb2 = float(data["b_gate_2"][0])
        rc = lib().nz_init_wdl_gate(_fptr(gw0), _fptr(gb0), _fptr(gw2), gb2, int(gw0.shape[0]))
        if rc != 0:
            raise RuntimeError(f"nz_init_wdl_gate failed: {rc}")
        gate_arrays = (gw0, gb0, gw2)
    _WEIGHTS = (emb, b0, w1, b1, w_wdl, b_wdl, w_pol, b_pol, tuple(experts), gate_arrays)
    return {"H": H, "H2": H2, "features": int(emb.shape[0]) - 1,
            "wdl_experts": len(experts), "gated": gated}


def load_model_second(npz_path) -> dict:
    """Copy a second exported model into the native library for ensemble disagreement."""
    global _WEIGHTS2
    data = np.load(npz_path)
    emb = np.ascontiguousarray(data["emb"], dtype=np.float32)
    b0 = np.ascontiguousarray(data["b0"], dtype=np.float32)
    w1 = np.ascontiguousarray(data["w1"], dtype=np.float32)
    b1 = np.ascontiguousarray(data["b1"], dtype=np.float32)
    if "w_wdl" in data.files:
        w_wdl = np.ascontiguousarray(data["w_wdl"], dtype=np.float32)
        b_wdl = np.ascontiguousarray(data["b_wdl"], dtype=np.float32)
    else:
        w_wdl = np.ascontiguousarray(data["w_wdl_0"], dtype=np.float32)
        b_wdl = np.ascontiguousarray(data["b_wdl_0"], dtype=np.float32)
    w_pol = np.ascontiguousarray(data["w_pol"], dtype=np.float32)
    b_pol = np.ascontiguousarray(data["b_pol"], dtype=np.float32)
    H = emb.shape[1]
    H2 = b1.shape[0]
    rc = lib().nz_init_nnue_second(
        _fptr(emb), _fptr(b0), _fptr(w1), _fptr(b1), _fptr(w_wdl), _fptr(b_wdl),
        _fptr(w_pol), _fptr(b_pol), H, H2, emb.shape[0],
    )
    if rc != 0:
        raise RuntimeError(f"nz_init_nnue_second failed: {rc}")
    _WEIGHTS2 = (emb, b0, w1, b1, w_wdl, b_wdl, w_pol, b_pol)
    return {"H": H, "H2": H2, "features": int(emb.shape[0]) - 1}


def clear_model_second() -> None:
    global _WEIGHTS2
    lib().nz_clear_nnue_second()
    _WEIGHTS2 = None


def perft(fen: str, depth: int) -> int:
    return int(lib().nz_perft(fen.encode(), int(depth)))


def legal_moves(fen: str) -> list[int]:
    out = (ctypes.c_int * 256)()
    n = lib().nz_legal_moves(fen.encode(), out)
    if n < 0:
        raise ValueError(f"bad FEN: {fen}")
    return [int(out[i]) for i in range(n)]


def eval_fen(fen: str):
    wdl = (ctypes.c_float * 3)()
    cp = ctypes.c_float()
    rc = lib().nz_eval_fen(fen.encode(), wdl, ctypes.byref(cp))
    if rc != 0:
        raise RuntimeError(f"nz_eval_fen failed: {rc}")
    return np.array([wdl[i] for i in range(3)], dtype=np.float32), float(cp.value)


def policy_logits(fen: str, pol_indices) -> np.ndarray:
    idx = np.ascontiguousarray(pol_indices, dtype=np.int32)
    out = np.zeros(len(idx), dtype=np.float32)
    rc = lib().nz_policy_logits_fen(
        fen.encode(), idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(idx), _fptr(out)
    )
    if rc != 0:
        raise RuntimeError(f"nz_policy_logits_fen failed: {rc}")
    return out


def search_fen(fen: str, max_depth: int = 64, time_limit: float = 0.0, node_limit: int = 0,
               tt_bits: int = 18) -> dict:
    bm = ctypes.c_int()
    score = ctypes.c_int()
    depth = ctypes.c_int()
    elapsed = ctypes.c_double()
    nodes = ctypes.c_ulonglong()
    rc = lib().nz_search_fen(
        fen.encode(), int(max_depth), float(time_limit), int(node_limit), int(tt_bits),
        ctypes.byref(bm), ctypes.byref(score), ctypes.byref(depth), ctypes.byref(elapsed),
        ctypes.byref(nodes),
    )
    if rc != 0:
        raise RuntimeError(f"nz_search_fen failed: {rc}")
    return {"best_move": int(bm.value), "score": int(score.value), "depth": int(depth.value),
            "nodes": int(nodes.value), "elapsed": float(elapsed.value),
            "nps": (int(nodes.value) / float(elapsed.value)) if elapsed.value > 0 else 0.0}


def eval_fen_second(fen: str):
    wdl = (ctypes.c_float * 3)()
    cp = ctypes.c_float()
    rc = lib().nz_eval_fen_second(fen.encode(), wdl, ctypes.byref(cp))
    if rc != 0:
        raise RuntimeError(f"nz_eval_fen_second failed: {rc}")
    return np.array([wdl[i] for i in range(3)], dtype=np.float32), float(cp.value)


def uncertainty_fen(fen: str) -> dict:
    ent = ctypes.c_float()
    dis = ctypes.c_float()
    wdl = (ctypes.c_float * 3)()
    rc = lib().nz_uncertainty_fen(fen.encode(), ctypes.byref(ent), ctypes.byref(dis), wdl)
    if rc != 0:
        raise RuntimeError(f"nz_uncertainty_fen failed: {rc}")
    return {
        "entropy": float(ent.value),
        "disagreement": float(dis.value),
        "wdl": np.array([wdl[i] for i in range(3)], dtype=np.float32),
    }


def search_ex(fen: str, config: dict | None = None) -> dict:
    """Extended alpha-beta search: hybrid options and root move scores."""
    cfg_dict = dict(SEARCH_DEFAULTS)
    if config:
        unknown = set(config) - set(SEARCH_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown search config keys: {sorted(unknown)}")
        cfg_dict.update(config)
    cfg = NZSearchConfig()
    for k, v in cfg_dict.items():
        if isinstance(getattr(cfg, k), float) or k in (
            "time_limit", "policy_order_weight", "entropy_thresh",
            "verify_entropy_thresh", "verify_disagreement_thresh",
        ):
            setattr(cfg, k, float(v))
        elif k in ("node_limit",):
            setattr(cfg, k, int(v))
        elif k in ("policy_ordering", "uncertainty_ext", "verify_enabled", "use_lmr", "check_extension"):
            setattr(cfg, k, int(bool(v)))
        else:
            setattr(cfg, k, int(v))
    out = NZSearchOutput()
    rc = lib().nz_search_ex(fen.encode(), ctypes.byref(cfg), ctypes.byref(out))
    if rc != 0:
        raise RuntimeError(f"nz_search_ex failed: {rc}")
    nr = min(int(out.n_root), 256)
    moves = [int(out.root_moves[i]) for i in range(nr)]
    scores = [int(out.root_scores[i]) for i in range(nr)]
    elapsed = float(out.elapsed)
    nodes = int(out.nodes)
    return {
        "best_move": int(out.best_move),
        "score": int(out.score),
        "depth": int(out.depth),
        "verify_extra": int(out.verify_extra),
        "elapsed": elapsed,
        "nodes": nodes,
        "nps": (nodes / elapsed) if elapsed > 0 else 0.0,
        "root_entropy": float(out.root_entropy),
        "root_disagreement": float(out.root_disagreement),
        "root_uncertainty": float(out.root_uncertainty),
        "root_moves": moves,
        "root_scores": scores,
    }


def gumbel_search(fen: str, mode: int = 1, top_k: int = 8, sims: int = 64, cpuct: float = 1.5,
                  gumbel_scale: float = 1.0, seed: int = 1) -> dict:
    bm = ctypes.c_int()
    nc = ctypes.c_int()
    moves = (ctypes.c_int * 256)()
    priors = (ctypes.c_float * 256)()
    probs = (ctypes.c_float * 256)()
    qs = (ctypes.c_float * 256)()
    ent = ctypes.c_float()
    used = ctypes.c_int()
    rc = lib().nz_gumbel_search(
        fen.encode(), int(mode), int(top_k), int(sims), float(cpuct), float(gumbel_scale),
        int(seed), ctypes.byref(bm), ctypes.byref(nc), moves, priors, probs, qs,
        ctypes.byref(ent), ctypes.byref(used),
    )
    if rc != 0:
        raise RuntimeError(f"nz_gumbel_search failed: {rc}")
    n = min(int(nc.value), 256)
    return {
        "best_move": int(bm.value),
        "n_candidates": n,
        "moves": [int(moves[i]) for i in range(n)],
        "priors": [float(priors[i]) for i in range(n)],
        "visit_probs": [float(probs[i]) for i in range(n)],
        "q_values": [float(qs[i]) for i in range(n)],
        "root_entropy": float(ent.value),
        "sims_used": int(used.value),
    }


def selfplay(out_path, num_games: int, sims: int, cpuct: float = 1.5, dirichlet_alpha: float = 0.3,
             dirichlet_eps: float = 0.25, temp_moves: int = 6, temperature: float = 1.0,
             max_plies: int = 80, seed: int = 1, threads: int = 1, start_fen: str = "") -> int:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    n = lib().nz_selfplay(
        start_fen.encode(), int(num_games), int(sims), float(cpuct), float(dirichlet_alpha),
        float(dirichlet_eps), int(temp_moves), float(temperature), int(max_plies),
        int(seed), int(threads), str(out_path).encode(),
    )
    if n < 0:
        raise RuntimeError("nz_selfplay failed")
    return int(n)


def acc_selftest(fen: str, plies: int = 64, seed: int = 1) -> float:
    """Max abs difference between incremental accumulator updates and a full refresh."""
    return float(lib().nz_acc_selftest(fen.encode(), int(plies), int(seed)))


class NativeSearchEngine:
    """Callable board -> move compatible with novazero.engine.match."""

    def __init__(self, depth: int = 64, time_limit: float = 0.0, node_limit: int = 0,
                 tt_bits: int = 18, config: dict | None = None):
        self.depth = depth
        self.time_limit = time_limit
        self.node_limit = node_limit
        self.tt_bits = tt_bits
        self.config = dict(config or {})
        self.last_info = None

    def __call__(self, bd):
        cfg = dict(self.config)
        cfg.update({
            "max_depth": self.depth,
            "time_limit": self.time_limit,
            "node_limit": self.node_limit,
            "tt_bits": self.tt_bits,
        })
        info = search_ex(bd.fen(), cfg)
        self.last_info = info
        return info["best_move"]
