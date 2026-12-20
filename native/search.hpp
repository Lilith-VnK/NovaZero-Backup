// NovaZero native alpha-beta search: iterative deepening PVS, quiescence, TT, killers/history.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

#include "nnue.hpp"

namespace nz {

constexpr int SEARCH_MATE = 100000;
constexpr int SEARCH_INF = 1000000;
constexpr int MAX_PLY = 128;

inline int piece_score_value(int p) {
    static const int vals[7] = {0, 100, 320, 330, 500, 900, 20000};
    return vals[p];
}

struct TTEntry {
    uint64_t key;
    int32_t score;
    int16_t depth;
    int16_t flag;  // 0 exact, 1 lower, 2 upper
    int32_t move;
};

struct SearchResult {
    int best_move = 0;
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    double elapsed = 0.0;
    int n_root = 0;
    int root_moves[256];
    int root_scores[256];
    float root_entropy = 0.0f;
    float root_disagreement = 0.0f;
    float root_uncertainty = 0.0f;
    int verify_extra = 0;
};

struct SearchParams {
    int max_depth = 64;
    double time_limit = 0.0;  // seconds, 0 = none
    uint64_t node_limit = 0;  // 0 = none
    int tt_bits = 18;
    int max_qply = 8;
    // Phase 3 hybrid search options (all off by default = Phase 2 behaviour)
    bool policy_ordering = false;
    int policy_max_ply = 24;
    int policy_topk = 0;            // >0: keep top-k policy quiet moves as candidates
    int policy_prune_min_depth = 3;
    int policy_prune_max_ply = 12;
    float policy_order_weight = 1.0f;
    bool uncertainty_ext = false;
    float entropy_thresh = 0.55f;
    int uncertainty_max_ext = 1;
    int uncertainty_max_ply = 40;
    bool verify_enabled = false;
    int verify_extra_depth = 2;
    float verify_entropy_thresh = 0.6f;
    float verify_disagreement_thresh = 0.05f;
    int refine_root_moves = 0;      // >0: exact re-search of top candidates
    int root_refine_margin = 150;
    bool use_lmr = true;
    bool check_extension = false;
};

inline float wdl_entropy_norm(const float wdl[3]) {
    float h = 0.0f;
    for (int i = 0; i < 3; ++i)
        if (wdl[i] > 1e-12f) h -= wdl[i] * std::log(wdl[i]);
    return h / std::log(3.0f);
}

inline float wdl_tv(const float a[3], const float b[3]) {
    return 0.5f * (std::fabs(a[0] - b[0]) + std::fabs(a[1] - b[1]) + std::fabs(a[2] - b[2]));
}

struct SearchCtx {
    const NNUEWeights* w = nullptr;
    const NNUEWeights* w2 = nullptr;  // optional ensemble member for disagreement
    Position pos;
    int H = 0;
    std::vector<float> acc;
    uint64_t nodes = 0;
    bool stop = false;
    double deadline = 0.0;  // steady_clock seconds
    uint64_t node_limit = 0;
    TTEntry* tt = nullptr;
    size_t tt_mask = 0;
    int killers[MAX_PLY][2];
    int history[64][64];
    int max_qply = 8;
    bool policy_ordering = false;
    int policy_max_ply = 24;
    int policy_topk = 0;
    int policy_prune_min_depth = 3;
    int policy_prune_max_ply = 12;
    float policy_order_weight = 1.0f;
    bool uncertainty_ext = false;
    float entropy_thresh = 0.55f;
    int uncertainty_max_ext = 1;
    int uncertainty_max_ply = 40;
    bool use_lmr = true;
    bool check_extension = false;
    uint64_t path[MAX_PLY + 2];

    inline float* acc_at(int ply) { return acc.data() + (size_t)ply * 2 * H; }
    inline const float* acc_at(int ply) const { return acc.data() + (size_t)ply * 2 * H; }

    inline void check_stop() {
        if ((nodes & 255) == 0) {
            if (deadline > 0.0) {
                auto now = std::chrono::duration<double>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
                if (now >= deadline) stop = true;
            }
            if (node_limit > 0 && nodes >= node_limit) stop = true;
        }
    }

    inline int eval_cp(int ply) {
        int persp = pos.turn == WHITE ? 0 : 1;
        float h2[1024];
        ev_hidden(*w, acc_at(ply), persp, h2);
        float wdl[3];
        int material = position_material(pos);
        int expert = NNUEWeights::material_expert(material, w->n_wdl_experts());
        ev_wdl_from_hidden_expert(*w, expert, material, h2, wdl);
        return (int)std::lround(cp_from_wdl(wdl));
    }

    inline float eval_entropy(int ply) {
        int persp = pos.turn == WHITE ? 0 : 1;
        float h2[1024];
        ev_hidden(*w, acc_at(ply), persp, h2);
        float wdl[3];
        int material = position_material(pos);
        int expert = NNUEWeights::material_expert(material, w->n_wdl_experts());
        ev_wdl_from_hidden_expert(*w, expert, material, h2, wdl);
        return wdl_entropy_norm(wdl);
    }
};

// Normalized policy priors over the given move list at the current node.
inline bool compute_policy_priors(const SearchCtx& ctx, const int* moves, int n, int ply,
                                  float* probs) {
    if (!ctx.w || !ctx.w->loaded() || n <= 0 || n > 256 || ply > ctx.policy_max_ply) return false;
    float h2[1024];
    int persp = ctx.pos.turn == WHITE ? 0 : 1;
    ev_hidden(*ctx.w, ctx.acc_at(ply), persp, h2);
    float logits[256];
    float mx = -1e30f;
    for (int i = 0; i < n; ++i) {
        int pi = move_policy_index(ctx.pos, moves[i]);
        float lg = pi >= 0 ? policy_logit(*ctx.w, h2, pi) : -1e30f;
        logits[i] = lg;
        if (lg > mx) mx = lg;
    }
    if (mx <= -1e29f) return false;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        probs[i] = std::exp(logits[i] - mx);
        sum += probs[i];
    }
    if (sum <= 0.0f) return false;
    for (int i = 0; i < n; ++i) probs[i] /= sum;
    return true;
}

// Candidate pruning: keep tactics, promotions, TT move and the top-k quiet moves by policy prior.
inline int prune_candidates(const SearchCtx& ctx, int* moves, int n, int tt_move, int ply,
                            int depth) {
    if (ctx.policy_topk <= 0 || ply <= 0 || ply > ctx.policy_prune_max_ply ||
        depth < ctx.policy_prune_min_depth || n <= 1 || in_check(ctx.pos, ctx.pos.turn))
        return n;
    float priors[256];
    if (!compute_policy_priors(ctx, moves, n, ply, priors)) return n;
    int kept[256], nk = 0;
    struct Rest { int move; float prior; };
    Rest rest[256];
    int nr = 0;
    for (int i = 0; i < n; ++i) {
        int m = moves[i];
        int to = move_to(m);
        bool tactical = ctx.pos.board[to] != 0 || move_prom(m) != 0 || m == tt_move;
        if (tactical) {
            kept[nk++] = m;
        } else {
            rest[nr++] = {m, priors[i]};
        }
    }
    int k = ctx.policy_topk;
    if (nr > k) {
        for (int a = 0; a < k; ++a) {
            int bi = a;
            for (int b = a + 1; b < nr; ++b)
                if (rest[b].prior > rest[bi].prior) bi = b;
            Rest tmp = rest[a];
            rest[a] = rest[bi];
            rest[bi] = tmp;
        }
        nr = k;
    }
    for (int a = 0; a < nr && nk < 256; ++a) kept[nk++] = rest[a].move;
    if (nk <= 0) return n;
    for (int a = 0; a < nk; ++a) moves[a] = kept[a];
    return nk;
}

inline void do_make(SearchCtx& ctx, int m, Undo& u, int ply) {
    Position old = ctx.pos;
    std::memcpy(ctx.acc_at(ply + 1), ctx.acc_at(ply), sizeof(float) * 2 * ctx.H);
    make_move(ctx.pos, m, u);
    acc_apply_delta(*ctx.w, old, ctx.pos, ctx.acc_at(ply + 1));
    if (ply + 1 <= MAX_PLY) ctx.path[ply + 1] = ctx.pos.hash;
}

inline bool is_repetition(const SearchCtx& ctx, int ply) {
    for (int i = ply - 2; i >= 0; i -= 2)
        if (ctx.path[i] == ctx.pos.hash) return true;
    return false;
}

inline int order_score(const SearchCtx& ctx, int m, int tt_move, int ply, float prior = 0.0f) {
    if (m == tt_move) return 100000000;
    int to = move_to(m), frm = move_from(m);
    int victim = ctx.pos.board[to];
    int attacker = ctx.pos.board[frm];
    int key = 0;
    if (victim) {
        int vt = victim > 0 ? victim : -victim;
        int at = attacker > 0 ? attacker : -attacker;
        key = piece_score_value(vt) * 10 - piece_score_value(at);
    } else if (move_prom(m)) {
        key = 9000 + piece_score_value(move_prom(m));
    }
    if (ply < MAX_PLY) {
        if (m == ctx.killers[ply][0]) key += 900;
        else if (m == ctx.killers[ply][1]) key += 800;
    }
    if (ctx.policy_ordering && prior > 0.0f)
        key += (int)(ctx.policy_order_weight * 4000.0f * prior);
    int h = ctx.history[frm][to];
    if (h > 400) h = 400;
    return key + h;
}

inline void order_moves(SearchCtx& ctx, int* moves, int n, int tt_move, int ply,
                        bool allow_policy = false) {
    float priors[256];
    bool use_prior = allow_policy && ctx.policy_ordering && n > 1 &&
                     compute_policy_priors(ctx, moves, n, ply, priors);
    int scores[256];
    for (int i = 0; i < n; ++i)
        scores[i] = order_score(ctx, moves[i], tt_move, ply, use_prior ? priors[i] : 0.0f);
    for (int i = 1; i < n; ++i) {
        int m = moves[i], s = scores[i];
        int j = i - 1;
        while (j >= 0 && scores[j] < s) {
            moves[j + 1] = moves[j];
            scores[j + 1] = scores[j];
            --j;
        }
        moves[j + 1] = m;
        scores[j + 1] = s;
    }
}

inline int qsearch(SearchCtx& ctx, int alpha, int beta, int ply, int qply) {
    ctx.nodes++;
    ctx.check_stop();
    if (ctx.stop) return 0;
    if (ply >= MAX_PLY) return ctx.eval_cp(ply - 1);
    if (qply >= ctx.max_qply) return ctx.eval_cp(ply);
    int turn = ctx.pos.turn;
    int moves[256];
    if (in_check(ctx.pos, turn)) {
        int n = legal_moves(ctx.pos, moves);
        if (n == 0) return -SEARCH_MATE + ply;
        order_moves(ctx, moves, n, 0, ply);
        int best = -SEARCH_INF;
        for (int i = 0; i < n; ++i) {
            Undo u;
            do_make(ctx, moves[i], u, ply);
            int score = -qsearch(ctx, -beta, -alpha, ply + 1, qply + 1);
            unmake_move(ctx.pos, moves[i], u);
            if (ctx.stop) return 0;
            if (score > best) best = score;
            if (score > alpha) alpha = score;
            if (alpha >= beta) return score;
        }
        return best;
    }
    int stand = ctx.eval_cp(ply);
    if (stand >= beta) return stand;
    if (stand > alpha) alpha = stand;
    int pseudo[256];
    int np = pseudo_moves(ctx.pos, pseudo);
    int caps[256], nc = 0;
    for (int i = 0; i < np; ++i) {
        int m = pseudo[i];
        if (ctx.pos.board[move_to(m)] != 0 || move_prom(m) != 0) caps[nc++] = m;
    }
    order_moves(ctx, caps, nc, 0, ply);
    for (int i = 0; i < nc; ++i) {
        Undo u;
        do_make(ctx, caps[i], u, ply);
        if (is_attacked(ctx.pos, ctx.pos.king_sq[king_idx(-ctx.pos.turn)], ctx.pos.turn)) {
            unmake_move(ctx.pos, caps[i], u);
            continue;
        }
        int score = -qsearch(ctx, -beta, -alpha, ply + 1, qply + 1);
        unmake_move(ctx.pos, caps[i], u);
        if (ctx.stop) return 0;
        if (score > alpha) alpha = score;
        if (alpha >= beta) return score;
    }
    return alpha;
}

inline int negamax(SearchCtx& ctx, int depth, int alpha, int beta, int ply, int ext = 0) {
    ctx.nodes++;
    ctx.check_stop();
    if (ctx.stop) return 0;
    if (ply > 0 && ctx.pos.halfmove >= 100) return 0;
    if (ply > 0 && is_repetition(ctx, ply)) return 0;
    if (ply >= MAX_PLY) return ctx.eval_cp(ply - 1);
    int alpha_orig = alpha;
    uint64_t key = ctx.pos.hash;
    TTEntry& te = ctx.tt[key & ctx.tt_mask];
    int tt_move = 0;
    if (te.key == key) {
        tt_move = te.move;
        if (te.depth >= depth && std::abs(te.score) < SEARCH_MATE - 1000) {
            if (te.flag == 0) return te.score;
            if (te.flag == 1 && te.score >= beta) return te.score;
            if (te.flag == 2 && te.score <= alpha) return te.score;
        }
    }
    if (depth <= 0) {
        if (ctx.uncertainty_ext && ext < ctx.uncertainty_max_ext && ply < ctx.uncertainty_max_ply &&
            ctx.eval_entropy(ply) >= ctx.entropy_thresh) {
            depth = 1;
            ext += 1;
        } else {
            return qsearch(ctx, alpha, beta, ply, 0);
        }
    }
    int moves[256];
    int n = legal_moves(ctx.pos, moves);
    bool in_chk = in_check(ctx.pos, ctx.pos.turn);
    if (n == 0) return in_chk ? (-SEARCH_MATE + ply) : 0;
    if (ctx.check_extension && in_chk && ext < 8 && depth < 32) {
        depth += 1;
        ext += 1;
    }
    n = prune_candidates(ctx, moves, n, tt_move, ply, depth);
    order_moves(ctx, moves, n, tt_move, ply, true);
    int best_score = -SEARCH_INF;
    int best_move = moves[0];
    for (int i = 0; i < n; ++i) {
        int m = moves[i];
        int to = move_to(m);
        int victim = ctx.pos.board[to];
        bool is_quiet = victim == 0 && move_prom(m) == 0;
        int red = 0;
        if (ctx.use_lmr && i >= 4 && depth >= 3 && is_quiet && !in_chk) {
            red = (i >= 8 && depth >= 5) ? 2 : 1;
        }
        Undo u;
        do_make(ctx, m, u, ply);
        int score;
        if (i == 0) {
            score = -negamax(ctx, depth - 1, -beta, -alpha, ply + 1, ext);
        } else {
            score = -negamax(ctx, depth - 1 - red, -alpha - 1, -alpha, ply + 1, ext);
            if (alpha < score && score < beta)
                score = -negamax(ctx, depth - 1, -beta, -alpha, ply + 1, ext);
            else if (red > 0 && score > alpha)
                score = -negamax(ctx, depth - 1, -beta, -alpha, ply + 1, ext);
        }
        unmake_move(ctx.pos, m, u);
        if (ctx.stop) return 0;
        if (score > best_score) {
            best_score = score;
            best_move = m;
        }
        if (score > alpha) alpha = score;
        if (alpha >= beta) {
            if (is_quiet && ply < MAX_PLY) {
                if (ctx.killers[ply][0] != m) {
                    ctx.killers[ply][1] = ctx.killers[ply][0];
                    ctx.killers[ply][0] = m;
                }
                ctx.history[move_from(m)][to] += depth * depth;
            }
            break;
        }
    }
    if (std::abs(best_score) < SEARCH_MATE - 1000) {
        int flag = best_score <= alpha_orig ? 2 : (best_score >= beta ? 1 : 0);
        if (te.key != key || depth >= te.depth) {
            te.key = key;
            te.depth = (int16_t)depth;
            te.flag = (int16_t)flag;
            te.score = best_score;
            te.move = best_move;
        }
    }
    return best_score;
}

inline void root_move_uncertainty(SearchCtx& ctx, const NNUEWeights* w2, int move,
                                  float* entropy_out, float* disagree_out) {
    float entropy = 0.0f, disagree = 0.0f;
    Undo u;
    Position old = ctx.pos;
    (void)old;
    do_make(ctx, move, u, 0);
    int persp = ctx.pos.turn == WHITE ? 0 : 1;
    float wdl1[3];
    int material = position_material(ctx.pos);
    ev_wdl(*ctx.w, ctx.acc_at(1), persp, material, wdl1);
    entropy = wdl_entropy_norm(wdl1);
    if (w2 && w2->loaded() && w2->H == ctx.w->H) {
        std::vector<float> acc2((size_t)2 * w2->H);
        acc_refresh(*w2, ctx.pos, acc2.data());
        float wdl2[3];
        ev_wdl(*w2, acc2.data(), persp, material, wdl2);
        disagree = wdl_tv(wdl1, wdl2);
    }
    unmake_move(ctx.pos, move, u);
    *entropy_out = entropy;
    *disagree_out = disagree;
}

inline SearchResult search_position(const Position& root, const NNUEWeights& w,
                                    const SearchParams& params) {
    SearchCtx ctx;
    ctx.w = &w;
    const NNUEWeights* w2 = (W2().loaded() && W2().H == w.H && W2().H2 == w.H2) ? &W2() : nullptr;
    ctx.w2 = w2;
    ctx.pos = root;
    ctx.H = w.H;
    ctx.max_qply = params.max_qply;
    ctx.node_limit = params.node_limit;
    ctx.policy_ordering = params.policy_ordering;
    ctx.policy_max_ply = params.policy_max_ply;
    ctx.policy_topk = params.policy_topk;
    ctx.policy_prune_min_depth = params.policy_prune_min_depth;
    ctx.policy_prune_max_ply = params.policy_prune_max_ply;
    ctx.policy_order_weight = params.policy_order_weight;
    ctx.uncertainty_ext = params.uncertainty_ext;
    ctx.entropy_thresh = params.entropy_thresh;
    ctx.uncertainty_max_ext = params.uncertainty_max_ext;
    ctx.uncertainty_max_ply = params.uncertainty_max_ply;
    ctx.use_lmr = params.use_lmr;
    ctx.check_extension = params.check_extension;
    ctx.acc.assign((size_t)(MAX_PLY + 1) * 2 * w.H, 0.0f);
    acc_refresh(w, ctx.pos, ctx.acc_at(0));
    std::memset(ctx.path, 0, sizeof(ctx.path));
    ctx.path[0] = ctx.pos.hash;
    int tt_bits = params.tt_bits < 10 ? 10 : params.tt_bits;
    size_t tt_size = (size_t)1 << tt_bits;
    // Untimed (fixed-depth) searches keep a fresh table so repeated calls are deterministic
    // and verification scores match the main search. Timed searches reuse a persistent
    // per-thread table: reallocating and zeroing it on every call cost ~10-20 ms, which is
    // most of a 50 ms move budget.
    static thread_local std::vector<TTEntry> tt_pool;
    static thread_local std::vector<TTEntry> tt_fresh;
    if (params.time_limit > 0.0) {
        if (tt_pool.size() != tt_size) {
            tt_pool.assign(tt_size, TTEntry{0, 0, -1, 0, 0});
        }
        ctx.tt = tt_pool.data();
    } else {
        if (tt_fresh.size() != tt_size) {
            tt_fresh.resize(tt_size);
        }
        std::fill(tt_fresh.begin(), tt_fresh.end(), TTEntry{0, 0, -1, 0, 0});
        ctx.tt = tt_fresh.data();
    }
    ctx.tt_mask = tt_size - 1;
    auto t0 = std::chrono::steady_clock::now();
    std::memset(ctx.killers, 0, sizeof(ctx.killers));
    std::memset(ctx.history, 0, sizeof(ctx.history));
    if (params.time_limit > 0.0) {
        ctx.deadline = std::chrono::duration<double>(t0.time_since_epoch()).count() + params.time_limit;
    }
    int root_moves[256];
    int n_root = legal_moves(ctx.pos, root_moves);
    SearchResult res;
    res.best_move = n_root > 0 ? root_moves[0] : 0;
    res.score = 0;
    res.depth = 0;
    res.nodes = 0;
    res.elapsed = 0.0;
    res.n_root = n_root;
    for (int i = 0; i < n_root; ++i) {
        res.root_moves[i] = root_moves[i];
        res.root_scores[i] = -SEARCH_INF;
    }
    if (n_root == 0) {
        res.score = in_check(ctx.pos, ctx.pos.turn) ? -SEARCH_MATE : 0;
        return res;
    }
    int ordered[256];
    std::memcpy(ordered, root_moves, sizeof(int) * n_root);
    int prev_best = res.best_move;
    int target_depth = params.max_depth;
    bool verify_checked = false;
    for (int depth = 1; depth <= target_depth; ++depth) {
        // move previous iteration best first (with policy prior when enabled)
        order_moves(ctx, ordered, n_root, prev_best, 0, true);
        int scores[256];
        for (int i = 0; i < n_root; ++i) scores[i] = -SEARCH_INF;
        int alpha = -SEARCH_INF, beta = SEARCH_INF;
        int best_move = ordered[0];
        int best_score = -SEARCH_INF;
        for (int i = 0; i < n_root; ++i) {
            int m = ordered[i];
            Undo u;
            do_make(ctx, m, u, 0);
            int score;
            if (i == 0) {
                score = -negamax(ctx, depth - 1, -beta, -alpha, 1);
            } else {
                score = -negamax(ctx, depth - 1, -alpha - 1, -alpha, 1);
                if (alpha < score && score < beta)
                    score = -negamax(ctx, depth - 1, -beta, -alpha, 1);
            }
            unmake_move(ctx.pos, m, u);
            if (ctx.stop) break;
            scores[i] = score;
            if (score > best_score) {
                best_score = score;
                best_move = m;
            }
            if (score > alpha) alpha = score;
        }
        if (ctx.stop) break;
        res.best_move = best_move;
        res.score = best_score;
        res.depth = depth;
        prev_best = best_move;
        for (int j = 0; j < n_root; ++j) {
            int m = root_moves[j];
            int s = -SEARCH_INF;
            for (int i = 0; i < n_root; ++i)
                if (ordered[i] == m) {
                    s = scores[i];
                    break;
                }
            res.root_moves[j] = m;
            res.root_scores[j] = s;
        }
        if (std::abs(best_score) > SEARCH_MATE - 200) break;  // forced mate found
        if (params.node_limit > 0 && ctx.nodes >= params.node_limit) break;
        if (params.verify_enabled && !verify_checked && depth == params.max_depth) {
            verify_checked = true;
            float ent = 0.0f, dis = 0.0f;
            root_move_uncertainty(ctx, w2, best_move, &ent, &dis);
            res.root_entropy = ent;
            res.root_disagreement = dis;
            res.root_uncertainty = std::max(ent, dis);
            bool trigger = ent >= params.verify_entropy_thresh ||
                           (w2 && dis >= params.verify_disagreement_thresh);
            if (trigger && params.verify_extra_depth > 0)
                target_depth = params.max_depth + params.verify_extra_depth;
        }
        if (verify_checked && depth > params.max_depth)
            res.verify_extra = depth - params.max_depth;
    }
    // Optional exact root scoring for the top candidates (used by style/risk selection).
    if (params.refine_root_moves > 0 && res.depth > 0 && !ctx.stop &&
        std::abs(res.score) < SEARCH_MATE - 1000) {
        int idx[256];
        for (int i = 0; i < n_root; ++i) idx[i] = i;
        std::sort(idx, idx + n_root, [&](int a, int b) {
            return res.root_scores[a] > res.root_scores[b];
        });
        int refined = 0;
        int refine_best = res.score;
        for (int k = 0; k < n_root && refined < params.refine_root_moves; ++k) {
            int j = idx[k];
            if (res.root_scores[j] < refine_best - params.root_refine_margin) break;
            int m = root_moves[j];
            Undo u;
            do_make(ctx, m, u, 0);
            int score = -negamax(ctx, res.depth - 1, -SEARCH_INF, SEARCH_INF, 1);
            unmake_move(ctx.pos, m, u);
            if (ctx.stop) break;
            res.root_scores[j] = score;
            ++refined;
            if (score > refine_best) {
                refine_best = score;
                res.best_move = m;
                res.score = score;
            }
        }
    }
    if (res.depth > 0) {
        float ent = 0.0f, dis = 0.0f;
        root_move_uncertainty(ctx, w2, res.best_move, &ent, &dis);
        res.root_entropy = ent;
        res.root_disagreement = dis;
        res.root_uncertainty = std::max(ent, dis);
    }
    auto t1 = std::chrono::steady_clock::now();
    res.nodes = ctx.nodes;
    res.elapsed = std::chrono::duration<double>(t1 - t0).count();
    return res;
}

}  // namespace nz
