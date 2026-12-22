"""Alpha-beta search: iterative deepening PVS with quiescence, transposition table and ordering."""

from __future__ import annotations

import time

from . import board as B

MATE = 100000
INF = 1000000
PIECE_VALUE = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 20000}


class SearchResult:
    __slots__ = ("best_move", "score", "nodes", "depth", "elapsed")

    def __init__(self, best_move, score, nodes, depth, elapsed):
        self.best_move = best_move
        self.score = score
        self.nodes = nodes
        self.depth = depth
        self.elapsed = elapsed

    def as_dict(self):
        return {"best_move": self.best_move, "score": self.score, "nodes": self.nodes,
                "depth": self.depth, "elapsed": self.elapsed}


class Searcher:
    def __init__(self, eval_fn, policy_fn=None, policy_max_ply=2, policy_weight=10000.0,
                 use_nullmove=False, use_lmr=False, use_tt=True, eval_cache=True,
                 max_qply=8, node_limit=None):
        self.eval_fn = eval_fn
        self.policy_fn = policy_fn
        self.policy_max_ply = policy_max_ply
        self.policy_weight = policy_weight
        self.use_nullmove = use_nullmove
        self.use_lmr = use_lmr
        self.use_tt = use_tt
        self.eval_cache = eval_cache
        self.max_qply = max_qply
        self.node_limit = node_limit
        self.tt = {}
        self.nodes = 0
        self.killers = []
        self.history = {}
        self._eval_cache = {}
        self._policy_cache = {}
        self.deadline = None

    # ---------- helpers ----------
    def _eval(self, bd):
        if self.eval_cache:
            k = bd.zobrist()
            v = self._eval_cache.get(k)
            if v is None:
                v = self.eval_fn(bd)
                self._eval_cache[k] = v
            return v
        return self.eval_fn(bd)

    def _policy(self, bd):
        if self.policy_fn is None:
            return None
        k = bd.zobrist()
        v = self._policy_cache.get(k)
        if v is None:
            v = self.policy_fn(bd)
            self._policy_cache[k] = v
        return v

    def _check_time(self):
        if (self.nodes & 255) == 0:
            if self.deadline is not None and time.time() > self.deadline:
                raise TimeoutError
            if self.node_limit is not None and self.nodes >= self.node_limit:
                raise TimeoutError

    @staticmethod
    def _move_key(bd, m):
        to = B.move_to(m)
        victim = bd.board[to]
        attacker = bd.board[B.move_from(m)]
        if victim:
            return PIECE_VALUE[abs(victim)] * 10 - PIECE_VALUE[abs(attacker)]
        if B.move_prom(m):
            return 9000 + PIECE_VALUE[B.move_prom(m)]
        return 0

    def _order(self, bd, moves, tt_move, ply, use_policy):
        pol = self._policy(bd) if use_policy else None
        killers = self.killers[ply] if ply < len(self.killers) else ()
        hist = self.history
        scored = []
        for m in moves:
            if m == tt_move:
                key = 10 ** 9
            else:
                key = self._move_key(bd, m)
                if key == 0 and pol is not None:
                    key = self.policy_weight * pol.get(m, 0.0)
                if m in killers:
                    key += 500
                key += min(hist.get(m, 0), 400)
            scored.append((key, m))
        scored.sort(key=lambda x: -x[0])
        return [m for _, m in scored]

    # ---------- quiescence ----------
    def qsearch(self, bd, alpha, beta, ply):
        self.nodes += 1
        self._check_time()
        if ply >= self.max_qply:
            return self._eval(bd)
        turn = bd.turn
        if bd.is_attacked(bd.king_sq[turn], -turn):
            # in check: search all legal evasions; no stand-pat
            moves = bd.legal_moves()
            if not moves:
                return -MATE + ply
            moves.sort(key=lambda m: -self._move_key(bd, m))
            best = -INF
            for m in moves:
                undo = bd.make_move(m)
                score = -self.qsearch(bd, -beta, -alpha, ply + 1)
                bd.unmake_move(m, undo)
                if score >= beta:
                    return score
                if score > best:
                    best = score
                if score > alpha:
                    alpha = score
            return best
        stand = self._eval(bd)
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        caps = []
        for m in bd.pseudo_moves():
            to = B.move_to(m)
            if bd.board[to] != 0 or B.move_prom(m):
                caps.append(m)
        caps.sort(key=lambda m: -self._move_key(bd, m))
        for m in caps:
            undo = bd.make_move(m)
            if bd.is_attacked(bd.king_sq[turn], -turn):
                bd.unmake_move(m, undo)
                continue
            score = -self.qsearch(bd, -beta, -alpha, ply + 1)
            bd.unmake_move(m, undo)
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return alpha

    # ---------- main search ----------
    def negamax(self, bd, depth, alpha, beta, ply):
        self.nodes += 1
        self._check_time()
        if ply > 0 and bd.halfmove >= 100:
            return 0
        alpha_orig = alpha
        key = bd.zobrist()
        tt_move = None
        if self.use_tt and key in self.tt:
            e_depth, e_score, e_flag, e_move = self.tt[key]
            tt_move = e_move
            if e_depth >= depth and abs(e_score) < MATE - 1000:
                if e_flag == 0:
                    return e_score
                if e_flag == 1 and e_score >= beta:
                    return e_score
                if e_flag == 2 and e_score <= alpha:
                    return e_score
        if depth <= 0:
            return self.qsearch(bd, alpha, beta, ply)
        moves = bd.legal_moves()
        if not moves:
            return (-MATE + ply) if bd.in_check() else 0
        use_policy = self.policy_fn is not None and ply <= self.policy_max_ply
        moves = self._order(bd, moves, tt_move, ply, use_policy)
        best_score = -INF
        best_move = moves[0]
        turn = bd.turn
        for i, m in enumerate(moves):
            is_quiet = bd.board[B.move_to(m)] == 0 and not B.move_prom(m)
            undo = bd.make_move(m)
            if self.use_nullmove and i > 0 and depth >= 3 and is_quiet and abs(beta) < MATE - 1000 \
                    and not bd.is_attacked(bd.king_sq[-turn], turn):
                # shallow verification: null move with depth-1-reduction
                bd.turn = -bd.turn
                bd._hash ^= B.Z_TURN
                null_score = -self.negamax(bd, depth - 3, -beta, -beta + 1, ply + 1)
                bd.turn = -bd.turn
                bd._hash ^= B.Z_TURN
                if null_score >= beta:
                    bd.unmake_move(m, undo)
                    return null_score
            new_depth = depth - 1
            if self.use_lmr and i >= 4 and depth >= 3 and is_quiet and not bd.in_check():
                new_depth = depth - 2
            if i == 0:
                score = -self.negamax(bd, new_depth, -beta, -alpha, ply + 1)
            else:
                score = -self.negamax(bd, new_depth, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -self.negamax(bd, depth - 1, -beta, -alpha, ply + 1)
                elif new_depth != depth - 1 and score >= beta:
                    score = -self.negamax(bd, depth - 1, -beta, -alpha, ply + 1)
            bd.unmake_move(m, undo)
            if score > best_score:
                best_score = score
                best_move = m
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if is_quiet:
                    if ply < len(self.killers):
                        if m not in self.killers[ply]:
                            self.killers[ply][1] = self.killers[ply][0]
                            self.killers[ply][0] = m
                    else:
                        while len(self.killers) <= ply:
                            self.killers.append([None, None])
                        self.killers[ply] = [m, None]
                    self.history[m] = self.history.get(m, 0) + depth * depth
                break
        if self.use_tt and abs(best_score) < MATE - 1000:
            if best_score <= alpha_orig:
                flag = 2
            elif best_score >= beta:
                flag = 1
            else:
                flag = 0
            self.tt[key] = (depth, best_score, flag, best_move)
        return best_score

    def search(self, bd, max_depth=3, time_limit=None):
        t0 = time.time()
        bd = bd.copy()
        self.nodes = 0
        self.killers = []
        self.history = {}
        self._eval_cache = {}
        self._policy_cache = {}
        if time_limit is not None:
            self.deadline = t0 + time_limit
        else:
            self.deadline = None
        root_moves = bd.legal_moves()
        if not root_moves:
            return SearchResult(None, -MATE if bd.in_check() else 0, 0, 0, 0.0)
        best_move = root_moves[0]
        best_score = 0
        reached = 0
        for depth in range(1, max_depth + 1):
            try:
                score = self.negamax(bd, depth, -INF, INF, 0)
                e = self.tt.get(bd.zobrist())
                if e is not None and e[3] is not None and e[3] in set(root_moves):
                    candidate = e[3]
                else:
                    # root best move: recovered from TT is unreliable if exact search returned another move;
                    # run a final root scan to identify the best move at this depth
                    candidate = self._root_best(bd, depth)
            except TimeoutError:
                break
            reached = depth
            best_score = score
            best_move = candidate
        return SearchResult(best_move, best_score, self.nodes, reached, time.time() - t0)

    def _root_best(self, bd, depth):
        moves = self._order(bd, bd.legal_moves(), self.tt.get(bd.zobrist(), (0, 0, 0, None))[3], 0,
                            self.policy_fn is not None)
        alpha = -INF
        best = moves[0]
        for m in moves:
            undo = bd.make_move(m)
            score = -self.negamax(bd, depth - 1, -INF, -alpha, 1)
            bd.unmake_move(m, undo)
            if score > alpha:
                alpha = score
                best = m
        return best
