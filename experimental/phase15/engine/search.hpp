// NovaZero Phase 14 experimental engine: alpha-beta search with tunable parameters.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "board.hpp"
#include "nnue.hpp"

namespace nz15 {

struct SearchParams {
    int lmp_base = 3;
    int lmp_quad = 1;
    int fut_margin = 120;
    int fut_offset = 80;
    int rfp_margin = 85;
    int rfp_max_depth = 6;
    int nmp_r_base = 2;
    int nmp_r_div = 5;
    int asp_delta = 20;
    int hist_malus = 1;
    int hist_max = 1 << 22;
    int lmr_base_m = 750;
    int lmr_div_m = 2250;
    int lmr_pv_adj = 1;
    int lmr_hist_adj = 1;
    int lmr_min_depth = 3;
    int lmr_min_move = 3;
    int lmr_cap = 0;
    int lmr_cap_adj = 0;
    int see_prune_depth = 0;
    int see_prune_margin = 80;
    int q_delta = 180;
    int q_see_min = 0;
    int use_counter = 1;
};

constexpr int MAX_PLY = 128;
constexpr int INF = 32000;
constexpr int MATE = 31000;
constexpr int MATE_IN_MAX = MATE - MAX_PLY;
constexpr int EVAL_LIMIT = 29000;
constexpr int EVAL_NONE = 30001;

inline std::mutex& io_mutex() {
    static std::mutex m;
    return m;
}

struct Limits {
    int depth = 64;
    int64_t nodes = 0;
    int movetime = 0;
    int wtime = 0, btime = 0, winc = 0, binc = 0;
    int movestogo = 0;
    bool infinite = false;
};

struct TTEntry {
    uint64_t key;
    uint32_t move;
    int32_t score;
    int32_t eval;
    int16_t depth;
    uint8_t flag;
    uint8_t pad;
};
enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct RootMove {
    Move move;
    int score;
};

struct Searcher {
    Position& pos;
    const NnueWeights& w;
    std::vector<TTEntry> tt;
    size_t tt_mask = 0;
    Limits limits;
    SearchParams params;
    int lmr_t[64][64];
    std::atomic<bool> stop{false};
    std::atomic<bool> searching{false};
    std::chrono::steady_clock::time_point start_time;
    int64_t nodes = 0;
    int64_t node_limit = 0;
    int64_t time_hard_ms = 0;
    int64_t time_soft_ms = 0;
    int max_depth = 64;
    int root_depth = 0;
    int seldepth = 0;
    int root_score = 0;
    Move root_best = MOVE_NONE;

    Move killers[MAX_PLY + 2][2];
    int history[2][64][64];
    std::vector<std::string> root_filter;
    Move counter[64][64];
    Move prev_move = MOVE_NONE;

    Move pv[MAX_PLY + 2][MAX_PLY + 2];
    int pv_len[MAX_PLY + 2];

    alignas(64) float acc[MAX_PLY + 2][2][NNUE_MAX_H];

    Searcher(Position& p, const NnueWeights& weights) : pos(p), w(weights) {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(counter, 0, sizeof(counter));
        std::memset(pv_len, 0, sizeof(pv_len));
        set_hash_mb(64);
        rebuild_lmr();
    }

    void rebuild_lmr() {
        double base = params.lmr_base_m / 1000.0;
        double div = std::max(0.1, params.lmr_div_m / 1000.0);
        for (int d = 0; d < 64; ++d) {
            for (int m = 0; m < 64; ++m) {
                if (d < 1 || m < 1) {
                    lmr_t[d][m] = 0;
                } else {
                    double v = base + std::log((double)d) * std::log((double)m) / div;
                    lmr_t[d][m] = (int)(v + 0.5);
                }
            }
        }
    }

    void set_hash_mb(int mb) {
        size_t bytes = (size_t)std::max(1, mb) * 1024 * 1024;
        size_t n = 1;
        while (n * 2 * sizeof(TTEntry) <= bytes && n < (1u << 24)) n *= 2;
        tt.assign(n, TTEntry{0, 0, 0, 0, 0, TT_NONE, 0});
        tt_mask = n - 1;
    }
    void clear_state() {
        for (auto& e : tt) { e.key = 0; e.flag = TT_NONE; e.depth = 0; }
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(counter, 0, sizeof(counter));
        prev_move = MOVE_NONE;
    }

    int64_t elapsed_ms() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count();
    }

    void check_time() {
        if (time_hard_ms > 0 && elapsed_ms() >= time_hard_ms) stop.store(true, std::memory_order_relaxed);
    }

    inline int eval_cp(int ply) {
        float v = nnue_forward(acc[ply][pos.side], w);
        int iv = (int)std::lround(v);
        if (iv > EVAL_LIMIT) iv = EVAL_LIMIT;
        if (iv < -EVAL_LIMIT) iv = -EVAL_LIMIT;
        return iv;
    }

    inline void acc_copy(int from_ply, int to_ply) {
        std::memcpy(acc[to_ply][0], acc[from_ply][0], sizeof(float) * w.H);
        std::memcpy(acc[to_ply][1], acc[from_ply][1], sizeof(float) * w.H);
    }
    inline void acc_delta(int from_ply, int to_ply, const AccDelta& d) {
        acc_apply_delta(acc[to_ply][0], acc[to_ply][1], acc[from_ply][0], acc[from_ply][1], d, pos, w);
    }

    inline int tt_to(int s, int ply) const {
        if (s >= MATE_IN_MAX) return s + ply;
        if (s <= -MATE_IN_MAX) return s - ply;
        return s;
    }
    inline int tt_from(int s, int ply) const {
        if (s >= MATE_IN_MAX) return s - ply;
        if (s <= -MATE_IN_MAX) return s + ply;
        return s;
    }
    inline void store_tt(int depth, int score, uint8_t flag, Move move, int eval, int ply) {
        TTEntry& e = tt[pos.key & tt_mask];
        if (e.flag == TT_NONE || e.key != pos.key || depth >= (int)e.depth - 2) {
            e.key = pos.key;
            e.move = (uint32_t)move;
            e.score = tt_to(score, ply);
            e.eval = eval;
            e.depth = (int16_t)depth;
            e.flag = flag;
        }
    }

    inline bool is_capture(const Position& p, Move m) const {
        int from = move_from(m), to = move_to(m);
        if (p.board[to]) return true;
        int pc = p.board[from];
        if (piece_type(pc) == PAWN && to == p.ep && ((to & 7) != (from & 7))) return true;
        return move_promo(m) != 0;
    }

    void score_moves(const MoveList& ml, int* scores, Move tt_move, int ply, int static_eval, bool in_check) {
        const int side = pos.side;
        Move cm = (params.use_counter && prev_move) ? counter[move_from(prev_move) & 63][(move_to(prev_move)) & 63] : MOVE_NONE;
        for (int i = 0; i < ml.n; ++i) {
            Move m = ml.moves[i];
            int from = move_from(m), to = move_to(m);
            int pc = pos.board[from];
            if (m == tt_move) { scores[i] = 1 << 30; continue; }
            if (is_capture(pos, m)) {
                int victim = pos.board[to] ? piece_type(pos.board[to]) : PAWN;
                int s = see(pos, m);
                if (s >= 0) scores[i] = (1 << 26) + s * 4 + victim;
                else scores[i] = (1 << 20) + victim * 100 - piece_type(pc);
            } else {
                if (m == killers[ply][0]) scores[i] = (1 << 25);
                else if (m == killers[ply][1]) scores[i] = (1 << 24);
                else if (m == cm) scores[i] = (1 << 23);
                else {
                    int h = history[side][from][to];
                    if (h > (1 << 22)) h = 1 << 22;
                    scores[i] = h;
                }
                (void)static_eval;
                (void)in_check;
            }
        }
    }

    void score_moves_q(const MoveList& ml, int* scores, bool in_check) {
        for (int i = 0; i < ml.n; ++i) {
            Move m = ml.moves[i];
            if (!in_check && !is_capture(pos, m)) { scores[i] = -(1 << 28); continue; }
            if (is_capture(pos, m)) {
                scores[i] = see(pos, m);
            } else scores[i] = 0;
        }
    }

    inline void update_quiet_stats(Move m, int depth, int ply, int mover) {
        if (move_promo(m)) return;
        if (m != killers[ply][0]) {
            killers[ply][1] = killers[ply][0];
            killers[ply][0] = m;
        }
        int side = pos.side;
        int& h = history[side][move_from(m)][move_to(m)];
        h += depth * depth;
        if (h > (1 << 22)) h = 1 << 22;
        if (params.use_counter && prev_move) counter[move_from(prev_move) & 63][move_to(prev_move) & 63] = m;
        (void)mover;
    }

    int qsearch(int alpha, int beta, int ply) {
        if (stop.load(std::memory_order_relaxed)) return 0;
        ++nodes;
        if (node_limit > 0 && nodes >= node_limit) {
            stop.store(true, std::memory_order_relaxed);
            return 0;
        }
        if ((nodes & 1023) == 0) {
            check_time();
            if (stop.load(std::memory_order_relaxed)) return 0;
        }
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAX_PLY - 4) return eval_cp(ply);
        if (pos.is_repetition() || pos.halfmove >= 100) return 0;
        bool in_check = pos.in_check();
        int stand_pat = -INF;
        if (!in_check) {
            stand_pat = eval_cp(ply);
            if (stand_pat >= beta) return stand_pat;
            if (stand_pat > alpha) alpha = stand_pat;
        }
        MoveList ml;
        pos.generate_moves(ml);
        int scores[256];
        score_moves_q(ml, scores, in_check);
        int best = in_check ? -INF : stand_pat;
        int legal = 0;
        for (int i = 0; i < ml.n; ++i) {
            int bi = i;
            for (int j = i + 1; j < ml.n; ++j)
                if (scores[j] > scores[bi]) bi = j;
            if (bi != i) {
                std::swap(ml.moves[i], ml.moves[bi]);
                std::swap(scores[i], scores[bi]);
            }
            Move m = ml.moves[i];
            if (!in_check) {
                if (!is_capture(pos, m)) continue;
                if (scores[i] < params.q_see_min) continue;  // losing capture
                int victim = pos.board[move_to(m)] ? piece_type(pos.board[move_to(m)]) : PAWN;
                if (params.q_delta > 0 && stand_pat + PIECE_VALUE[victim] + params.q_delta < alpha &&
                    !move_promo(m)) continue;
            }
            AccDelta delta;
            if (!pos.make(m, &delta)) continue;
            legal++;
            acc_delta(ply, ply + 1, delta);
            int sc = -qsearch(-beta, -alpha, ply + 1);
            pos.unmake_move();
            if (stop.load(std::memory_order_relaxed)) return 0;
            if (sc > best) {
                best = sc;
                if (sc > alpha) {
                    alpha = sc;
                    if (sc >= beta) return sc;
                }
            }
        }
        if (in_check && legal == 0) return -MATE + ply;
        return best;
    }

    int negamax(int depth, int alpha, int beta, int ply) {
        pv_len[ply] = 0;
        if (stop.load(std::memory_order_relaxed)) return 0;
        ++nodes;
        if (node_limit > 0 && nodes >= node_limit) {
            stop.store(true, std::memory_order_relaxed);
            return 0;
        }
        if ((nodes & 1023) == 0) {
            check_time();
            if (stop.load(std::memory_order_relaxed)) return 0;
        }
        if (ply > 0 && (pos.is_repetition() || pos.halfmove >= 100 || pos.insufficient_material())) return 0;
        if (ply >= MAX_PLY - 4) return eval_cp(ply);
        bool in_check = pos.in_check();
        if (in_check) depth++;
        int malpha = std::max(alpha, -MATE + ply);
        int mbeta = std::min(beta, MATE - ply - 1);
        if (malpha >= mbeta) return malpha;
        if (depth <= 0) return qsearch(alpha, beta, ply);

        Move tt_move = MOVE_NONE;
        int tt_eval = EVAL_NONE;
        {
            TTEntry& e = tt[pos.key & tt_mask];
            if (e.flag != TT_NONE && e.key == pos.key) {
                tt_move = (Move)e.move;
                if (e.depth >= depth && ply > 0) {
                    int sc = tt_from(e.score, ply);
                    if (e.flag == TT_EXACT || (e.flag == TT_LOWER && sc >= beta) ||
                        (e.flag == TT_UPPER && sc <= alpha))
                        return sc;
                }
                if (e.eval > -EVAL_LIMIT && e.eval < EVAL_LIMIT) tt_eval = e.eval;
            }
        }
        int static_eval = (tt_eval != EVAL_NONE) ? tt_eval : eval_cp(ply);

        if (!in_check && depth <= params.rfp_max_depth && params.rfp_max_depth > 0 &&
            std::abs(beta) < MATE_IN_MAX && static_eval - params.rfp_margin * depth >= beta)
            return static_eval;

        if (!in_check && ply > 0 && depth >= 3 && static_eval >= beta && beta < MATE_IN_MAX &&
            (pos.by_type[pos.side][KNIGHT] | pos.by_type[pos.side][BISHOP] |
             pos.by_type[pos.side][ROOK] | pos.by_type[pos.side][QUEEN])) {
            int R = params.nmp_r_base + depth / std::max(1, params.nmp_r_div);
            pos.make_null();
            acc_copy(ply, ply + 1);
            int sc = -negamax(depth - 1 - R, -beta, -beta + 1, ply + 1);
            pos.unmake_null();
            if (stop.load(std::memory_order_relaxed)) return 0;
            if (sc >= beta) return beta;
        }

        MoveList ml;
        pos.generate_moves(ml);
        int scores[256];
        score_moves(ml, scores, tt_move, ply, static_eval, in_check);
        int best_score = -INF;
        Move best_move = MOVE_NONE;
        int legal = 0;
        bool pv_node = (beta - alpha) > 1;
        int orig_alpha = alpha;
        bool futility = !in_check && depth <= 3 && std::abs(alpha) < MATE_IN_MAX &&
                        static_eval + params.fut_margin * depth + params.fut_offset <= alpha;

        for (int i = 0; i < ml.n; ++i) {
            int bi = i;
            for (int j = i + 1; j < ml.n; ++j)
                if (scores[j] > scores[bi]) bi = j;
            if (bi != i) {
                std::swap(ml.moves[i], ml.moves[bi]);
                std::swap(scores[i], scores[bi]);
            }
            Move m = ml.moves[i];
            bool cap = is_capture(pos, m);
            if (!in_check && legal > 0 && !cap) {
                if (futility) continue;
                if (params.lmp_quad > 0 && depth <= params.lmp_base &&
                    legal > 3 + depth * depth * params.lmp_quad) continue;
            }
            if (params.see_prune_depth > 0 && !in_check && depth <= params.see_prune_depth &&
                legal > 0 && cap && !move_promo(m) &&
                see(pos, m) < -params.see_prune_margin * depth) continue;
            int mover = pos.board[move_from(m)];
            int alpha_before = alpha;
            AccDelta delta;
            if (!pos.make(m, &delta)) continue;
            legal++;
            acc_delta(ply, ply + 1, delta);
            Move saved_prev = prev_move;
            prev_move = m;
            int new_depth = depth - 1;
            int sc;
            if (legal == 1) {
                sc = -negamax(new_depth, -beta, -alpha, ply + 1);
            } else {
                int r = 0;
                bool reduce_ok = (depth >= params.lmr_min_depth && legal > params.lmr_min_move &&
                                  !in_check && (!cap || params.lmr_cap));
                if (reduce_ok) {
                    r = lmr_t[std::min(depth, 63)][std::min(legal, 63)];
                    if (cap) r += params.lmr_cap_adj;
                    if (pv_node) r -= params.lmr_pv_adj;
                    if (params.lmr_hist_adj > 0 && scores[i] > 0 && scores[i] < (1 << 20))
                        r -= params.lmr_hist_adj;
                    r = std::min(r, new_depth - 1);
                    if (r < 0) r = 0;
                }
                sc = -negamax(new_depth - r, -alpha - 1, -alpha, ply + 1);
                if (sc > alpha && r > 0) sc = -negamax(new_depth, -alpha - 1, -alpha, ply + 1);
                if (sc > alpha && sc < beta) sc = -negamax(new_depth, -beta, -alpha, ply + 1);
            }
            pos.unmake_move();
            prev_move = saved_prev;
            if (params.hist_malus > 0 && !cap && !move_promo(m) && sc <= alpha_before && depth >= 2) {
                int& h = history[pos.side][move_from(m)][move_to(m)];
                h -= params.hist_malus * depth * depth;
                if (h < -params.hist_max) h = -params.hist_max;
            }
            if (stop.load(std::memory_order_relaxed)) return 0;
            if (sc > best_score) {
                best_score = sc;
                best_move = m;
                if (sc > alpha) {
                    alpha = sc;
                    pv[ply][0] = m;
                    int child_len = pv_len[ply + 1];
                    if (child_len > MAX_PLY - 2) child_len = MAX_PLY - 2;
                    if (child_len > 0) std::memcpy(&pv[ply][1], &pv[ply + 1][0], sizeof(Move) * child_len);
                    pv_len[ply] = 1 + child_len;
                    if (sc >= beta) {
                        if (!cap) update_quiet_stats(m, depth, ply, mover);
                        store_tt(depth, sc, TT_LOWER, m, static_eval, ply);
                        return sc;
                    }
                }
            }
        }
        if (legal == 0) return in_check ? -MATE + ply : 0;
        store_tt(depth, best_score, best_score > orig_alpha ? TT_EXACT : TT_UPPER, best_move,
                 static_eval, ply);
        return best_score;
    }

    int search_root(int depth, int alpha, int beta, Move& out_best, std::vector<RootMove>& rms) {
        int best_score = -INF;
        int alpha_ = alpha;
        out_best = MOVE_NONE;
        Move saved_prev = prev_move;
        int move_idx = 0;
        for (size_t i = 0; i < rms.size(); ++i) {
            Move m = rms[i].move;
            prev_move = m;
            AccDelta delta;
            if (!pos.make(m, &delta)) continue;
            acc_delta(0, 1, delta);
            int sc;
            if (move_idx == 0) {
                sc = -negamax(depth - 1, -beta, -alpha_, 1);
            } else {
                sc = -negamax(depth - 1, -alpha_ - 1, -alpha_, 1);
                if (sc > alpha_ && sc < beta) sc = -negamax(depth - 1, -beta, -alpha_, 1);
            }
            pos.unmake_move();
            if (stop.load(std::memory_order_relaxed)) { prev_move = saved_prev; return 0; }
            move_idx++;
            if (sc > best_score) {
                best_score = sc;
                out_best = m;
                rms[i].score = sc;
                if (sc > alpha_) {
                    alpha_ = sc;
                    pv[0][0] = m;
                    int cl = pv_len[1];
                    if (cl > MAX_PLY - 2) cl = MAX_PLY - 2;
                    if (cl > 0) std::memcpy(&pv[0][1], &pv[1][0], sizeof(Move) * cl);
                    pv_len[0] = 1 + cl;
                    if (sc >= beta) break;
                }
            }
        }
        prev_move = saved_prev;
        if (move_idx == 0) return pos.in_check() ? -MATE : 0;
        std::stable_sort(rms.begin(), rms.end(),
                         [](const RootMove& a, const RootMove& b) { return a.score > b.score; });
        return best_score;
    }

    void print_info(int depth, int score, int64_t ms) {
        std::string s = "info depth " + std::to_string(depth) + " seldepth " +
                        std::to_string(std::max(seldepth, depth)) + " score ";
        if (std::abs(score) >= MATE_IN_MAX) {
            int plies = MATE - std::abs(score);
            int mtm = (plies + 1) / 2;
            s += "mate " + std::to_string(score > 0 ? mtm : -mtm);
        } else {
            s += "cp " + std::to_string(score);
        }
        int64_t nps = ms > 0 ? nodes * 1000 / ms : nodes * 1000;
        s += " nodes " + std::to_string(nodes) + " nps " + std::to_string(nps) + " time " +
             std::to_string(ms) + " pv";
        int plen = std::min(pv_len[0], 32);
        for (int i = 0; i < plen; ++i) s += " " + pos.move_to_uci(pv[0][i]);
        s += "\n";
        std::lock_guard<std::mutex> lk(io_mutex());
        fputs(s.c_str(), stdout);
        fflush(stdout);
    }

    void run() {
        searching.store(true);
        nodes = 0;
        seldepth = 0;
        prev_move = MOVE_NONE;
        start_time = std::chrono::steady_clock::now();
        half_history();
        acc_refresh(acc[0][0], acc[0][1], pos, w);

        MoveList ml;
        pos.generate_moves(ml);
        std::vector<RootMove> rms;
        rms.reserve(ml.n);
        for (int i = 0; i < ml.n; ++i) {
            AccDelta d;
            if (pos.make(ml.moves[i], &d)) {
                pos.unmake_move();
                rms.push_back({ml.moves[i], -INF});
            }
        }
        if (!root_filter.empty()) {
            std::vector<RootMove> ordered;
            for (const auto& u : root_filter) {
                for (const auto& rm : rms) {
                    if (pos.move_to_uci(rm.move) == u) {
                        bool seen = false;
                        for (const auto& o : ordered) if (o.move == rm.move) seen = true;
                        if (!seen) ordered.push_back(rm);
                    }
                }
            }
            if (!ordered.empty()) rms.swap(ordered);
        }
        Move prev_best = rms.empty() ? MOVE_NONE : rms[0].move;
        int prev_score = 0;
        root_best = prev_best;
        root_score = 0;

        time_hard_ms = 0;
        time_soft_ms = 0;
        node_limit = limits.nodes;
        if (limits.movetime > 0) {
            time_hard_ms = std::max<int64_t>(1, limits.movetime - 4);
            time_soft_ms = std::max<int64_t>(1, (int64_t)(limits.movetime * 0.8));
        } else if (limits.wtime > 0 || limits.btime > 0) {
            int64_t rem = pos.side == WHITE ? limits.wtime : limits.btime;
            int inc = pos.side == WHITE ? limits.winc : limits.binc;
            int moves = limits.movestogo > 0 ? limits.movestogo : 30;
            int64_t alloc = rem / moves + inc * 3 / 4;
            time_soft_ms = std::max<int64_t>(1, alloc * 3 / 4);
            time_hard_ms = std::max<int64_t>(1, std::min(rem / 2, alloc * 3));
        }
        max_depth = limits.infinite ? 64 : std::max(1, std::min(limits.depth, 64));

        for (int d = 1; d <= max_depth; ++d) {
            root_depth = d;
            int alpha = -INF, beta = INF;
            int delta = params.asp_delta;
            if (d >= 4 && std::abs(prev_score) < MATE_IN_MAX - 500) {
                alpha = std::max(-INF, prev_score - delta);
                beta = std::min(INF, prev_score + delta);
            }
            Move iter_best = MOVE_NONE;
            int iter_score = 0;
            bool aborted = false;
            while (true) {
                pv_len[0] = 0;
                iter_score = search_root(d, alpha, beta, iter_best, rms);
                if (stop.load(std::memory_order_relaxed)) { aborted = true; break; }
                if (iter_score <= alpha) {
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-INF, iter_score - delta);
                    delta *= 2;
                } else if (iter_score >= beta) {
                    beta = std::min(INF, iter_score + delta);
                    delta *= 2;
                } else break;
                if (alpha <= -INF && beta >= INF) break;
            }
            if (aborted) break;
            prev_best = (iter_best != MOVE_NONE) ? iter_best : prev_best;
            prev_score = iter_score;
            root_best = prev_best;
            root_score = iter_score;
            print_info(d, iter_score, elapsed_ms());
            if (time_soft_ms > 0 && elapsed_ms() >= time_soft_ms) break;
            if (node_limit > 0 && nodes >= node_limit) break;
            if (stop.load(std::memory_order_relaxed)) break;
            if (iter_score >= MATE_IN_MAX || iter_score <= -MATE_IN_MAX) {
                // verified mate distance found; stop early only if depth covers it
                if ((MATE - std::abs(iter_score)) <= 2 * d) break;
            }
        }
        root_best = prev_best;
        {
            std::lock_guard<std::mutex> lk(io_mutex());
            if (root_best == MOVE_NONE) {
                printf("bestmove 0000\n");
            } else {
                printf("bestmove %s\n", pos.move_to_uci(root_best).c_str());
            }
            fflush(stdout);
        }
        searching.store(false);
    }

    void half_history() {
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t) history[c][f][t] >>= 1;
    }
};

}  // namespace nz15
