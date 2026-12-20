// C ABI for the NovaZero native library (used by novazero/native.py via ctypes).
#include <cstring>
#include <string>
#include <vector>

#include "board.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "mcts.hpp"

extern "C" {

int nz_init_wdl_experts(const float* const* w_arrs, const float* const* b_arrs, int n_experts);
int nz_init_wdl_gate(const float* w0, const float* b0, const float* w2, float b2, int G);

int nz_init_nnue(const float* emb, const float* b0, const float* w1, const float* b1,
                 const float* w_wdl, const float* b_wdl, const float* w_pol, const float* b_pol,
                 int H, int H2, int N) {
    if (H <= 0 || H2 <= 0 || H > 1024 || H2 > 1024) return -1;
    if (N != nz::NUM_FEATURES_PADDED && N != nz::NUM_FEATURES_V2_PADDED) return -2;
    auto& w = nz::W();
    w.H = H;
    w.H2 = H2;
    w.n_features = N;
    w.emb.assign(emb, emb + (size_t)N * H);
    w.b0.assign(b0, b0 + H);
    w.w1.assign(w1, w1 + (size_t)H * H2);
    w.b1.assign(b1, b1 + H2);
    w.w_wdl.assign(w_wdl, w_wdl + (size_t)H2 * 3);
    w.b_wdl.assign(b_wdl, b_wdl + 3);
    w.w_pol.assign((size_t)nz::NUM_POLICY * H2, 0.0f);
    for (int j = 0; j < H2; ++j)
        for (int p = 0; p < nz::NUM_POLICY; ++p)
            w.w_pol[(size_t)p * H2 + j] = w_pol[(size_t)j * nz::NUM_POLICY + p];
    w.b_pol.assign(b_pol, b_pol + nz::NUM_POLICY);
    w.w_wdl_experts.clear();
    w.b_wdl_experts.clear();
    w.w_gate0.clear();
    w.b_gate0.clear();
    w.w_gate2.clear();
    w.b_gate2 = 0.0f;
    return 0;
}

int nz_init_wdl_experts(const float* const* w_arrs, const float* const* b_arrs, int n_experts) {
    auto& w = nz::W();
    if (n_experts < 0 || n_experts > nz::NNUEWeights::kMaxExperts) return -1;
    if (n_experts == 0) return 0;
    if (!w.loaded()) return -2;
    w.w_wdl_experts.clear();
    w.b_wdl_experts.clear();
    for (int e = 0; e < n_experts; ++e) {
        w.w_wdl_experts.emplace_back(w_arrs[e], w_arrs[e] + (size_t)w.H2 * 3);
        w.b_wdl_experts.emplace_back(b_arrs[e], b_arrs[e] + 3);
    }
    return 0;
}

int nz_init_wdl_gate(const float* w0, const float* b0, const float* w2, float b2, int G) {
    auto& w = nz::W();
    if (!w.loaded() || G <= 0 || G > 256) return -1;
    if (w.n_wdl_experts() < 2) return -2;
    w.w_gate0.assign(w0, w0 + G);
    w.b_gate0.assign(b0, b0 + G);
    w.w_gate2.assign(w2, w2 + G);
    w.b_gate2 = b2;
    return 0;
}

unsigned long long nz_perft(const char* fen, int depth) {
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return 0;
    return nz::perft(pos, depth);
}

int nz_legal_moves(const char* fen, int* out) {
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1;
    int moves[256];
    int n = nz::legal_moves(pos, moves);
    for (int i = 0; i < n; ++i) out[i] = moves[i];
    return n;
}

int nz_eval_fen(const char* fen, float* wdl_out, float* cp_out) {
    const auto& w = nz::W();
    if (!w.loaded()) return -1;
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1;
    std::vector<float> acc(2 * w.H);
    nz::acc_refresh(w, pos, acc.data());
    float wdl[3];
    nz::ev_wdl(w, acc.data(), pos.turn == nz::WHITE ? 0 : 1, nz::position_material(pos), wdl);
    if (wdl_out) {
        wdl_out[0] = wdl[0];
        wdl_out[1] = wdl[1];
        wdl_out[2] = wdl[2];
    }
    float cp = nz::cp_from_wdl(wdl);
    if (cp_out) *cp_out = cp;
    return 0;
}

int nz_policy_logits_fen(const char* fen, const int* pol_idx, int n, float* out) {
    const auto& w = nz::W();
    if (!w.loaded()) return -1;
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1;
    std::vector<float> acc(2 * w.H);
    nz::acc_refresh(w, pos, acc.data());
    float h2[1024];
    nz::ev_hidden(w, acc.data(), pos.turn == nz::WHITE ? 0 : 1, h2);
    for (int i = 0; i < n; ++i) out[i] = nz::policy_logit(w, h2, pol_idx[i]);
    return 0;
}

int nz_search_fen(const char* fen, int max_depth, double time_limit, unsigned long long node_limit,
                  int tt_bits, int* best_move_out, int* score_out, int* depth_out,
                  double* elapsed_out, unsigned long long* nodes_out) {
    const auto& w = nz::W();
    if (!w.loaded()) return -1;
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1;
    nz::SearchParams sp;
    sp.max_depth = max_depth;
    sp.time_limit = time_limit;
    sp.node_limit = node_limit;
    sp.tt_bits = tt_bits;
    nz::SearchResult r = nz::search_position(pos, w, sp);
    if (best_move_out) *best_move_out = r.best_move;
    if (score_out) *score_out = r.score;
    if (depth_out) *depth_out = r.depth;
    if (elapsed_out) *elapsed_out = r.elapsed;
    if (nodes_out) *nodes_out = r.nodes;
    return 0;
}

int nz_selfplay(const char* fen, int num_games, int sims, float cpuct, float dirichlet_alpha,
                float dirichlet_eps, int temp_moves, float temperature, int max_plies,
                unsigned long long seed, int threads, const char* out_path) {
    const auto& w = nz::W();
    if (!w.loaded()) return -1;
    nz::SelfPlayParams sp;
    sp.num_games = num_games;
    sp.sims = sims;
    sp.cpuct = cpuct;
    sp.dirichlet_alpha = dirichlet_alpha;
    sp.dirichlet_eps = dirichlet_eps;
    sp.temp_moves = temp_moves;
    sp.temperature = temperature;
    sp.max_plies = max_plies;
    sp.seed = seed;
    sp.threads = threads;
    if (fen && fen[0]) sp.start_fen = fen;
    return nz::run_selfplay(w, sp, out_path);
}

double nz_acc_selftest(const char* fen, int plies, unsigned long long seed) {
    const auto& w = nz::W();
    if (!w.loaded()) return -1.0;
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1.0;
    std::vector<float> inc(2 * w.H), ref(2 * w.H);
    nz::acc_refresh(w, pos, inc.data());
    std::mt19937_64 rng(seed);
    double max_diff = 0.0;
    for (int ply = 0; ply < plies; ++ply) {
        int moves[256];
        int n = nz::legal_moves(pos, moves);
        if (n == 0) break;
        int m = moves[rng() % n];
        nz::Position old = pos;
        nz::Undo u;
        nz::make_move(pos, m, u);
        nz::acc_apply_delta(w, old, pos, inc.data());
        nz::acc_refresh(w, pos, ref.data());
        for (int i = 0; i < 2 * w.H; ++i) {
            double d = std::fabs((double)inc[i] - (double)ref[i]);
            if (d > max_diff) max_diff = d;
        }
    }
    return max_diff;
}

typedef struct NZSearchConfig {
    int max_depth;
    double time_limit;
    unsigned long long node_limit;
    int tt_bits;
    int policy_ordering;
    int policy_max_ply;
    int policy_topk;
    int policy_prune_min_depth;
    int policy_prune_max_ply;
    float policy_order_weight;
    int uncertainty_ext;
    float entropy_thresh;
    int uncertainty_max_ext;
    int uncertainty_max_ply;
    int verify_enabled;
    int verify_extra_depth;
    float verify_entropy_thresh;
    float verify_disagreement_thresh;
    int refine_root_moves;
    int root_refine_margin;
    int use_lmr;
    int check_extension;
} NZSearchConfig;

typedef struct NZSearchOutput {
    int best_move;
    int score;
    int depth;
    int verify_extra;
    double elapsed;
    unsigned long long nodes;
    int n_root;
    float root_entropy;
    float root_disagreement;
    float root_uncertainty;
    int root_moves[256];
    int root_scores[256];
} NZSearchOutput;

int nz_init_nnue_second(const float* emb, const float* b0, const float* w1, const float* b1,
                        const float* w_wdl, const float* b_wdl, const float* w_pol, const float* b_pol,
                        int H, int H2, int N) {
    if (H <= 0 || H2 <= 0 || H > 1024 || H2 > 1024) return -1;
    if (N != nz::NUM_FEATURES_PADDED && N != nz::NUM_FEATURES_V2_PADDED) return -2;
    auto& w = nz::W2();
    w.H = H;
    w.H2 = H2;
    w.n_features = N;
    w.emb.assign(emb, emb + (size_t)N * H);
    w.b0.assign(b0, b0 + H);
    w.w1.assign(w1, w1 + (size_t)H * H2);
    w.b1.assign(b1, b1 + H2);
    w.w_wdl.assign(w_wdl, w_wdl + (size_t)H2 * 3);
    w.b_wdl.assign(b_wdl, b_wdl + 3);
    w.w_pol.assign((size_t)nz::NUM_POLICY * H2, 0.0f);
    for (int j = 0; j < H2; ++j)
        for (int p = 0; p < nz::NUM_POLICY; ++p)
            w.w_pol[(size_t)p * H2 + j] = w_pol[(size_t)j * nz::NUM_POLICY + p];
    w.b_pol.assign(b_pol, b_pol + nz::NUM_POLICY);
    return 0;
}

int nz_clear_nnue_second() {
    nz::W2() = nz::NNUEWeights{};
    return 0;
}

int nz_eval_fen_second(const char* fen, float* wdl_out, float* cp_out) {
    const auto& w = nz::W2();
    if (!w.loaded()) return -1;
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1;
    std::vector<float> acc(2 * w.H);
    nz::acc_refresh(w, pos, acc.data());
    float wdl[3];
    nz::ev_wdl(w, acc.data(), pos.turn == nz::WHITE ? 0 : 1, nz::position_material(pos), wdl);
    if (wdl_out) {
        wdl_out[0] = wdl[0];
        wdl_out[1] = wdl[1];
        wdl_out[2] = wdl[2];
    }
    if (cp_out) *cp_out = nz::cp_from_wdl(wdl);
    return 0;
}

int nz_uncertainty_fen(const char* fen, float* entropy_out, float* disagree_out, float* wdl_out) {
    const auto& w = nz::W();
    if (!w.loaded()) return -1;
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1;
    std::vector<float> acc(2 * w.H);
    nz::acc_refresh(w, pos, acc.data());
    float wdl1[3];
    nz::ev_wdl(w, acc.data(), pos.turn == nz::WHITE ? 0 : 1, nz::position_material(pos), wdl1);
    float ent = nz::wdl_entropy_norm(wdl1);
    float dis = 0.0f;
    const auto& w2 = nz::W2();
    if (w2.loaded() && w2.H == w.H && w2.H2 == w.H2) {
        std::vector<float> acc2(2 * w2.H);
        nz::acc_refresh(w2, pos, acc2.data());
        float wdl2[3];
        nz::ev_wdl(w2, acc2.data(), pos.turn == nz::WHITE ? 0 : 1, nz::position_material(pos), wdl2);
        dis = nz::wdl_tv(wdl1, wdl2);
    }
    if (entropy_out) *entropy_out = ent;
    if (disagree_out) *disagree_out = dis;
    if (wdl_out) {
        wdl_out[0] = wdl1[0];
        wdl_out[1] = wdl1[1];
        wdl_out[2] = wdl1[2];
    }
    return 0;
}

int nz_search_ex(const char* fen, const NZSearchConfig* cfg, NZSearchOutput* out) {
    const auto& w = nz::W();
    if (!w.loaded()) return -1;
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1;
    nz::SearchParams sp;
    if (cfg) {
        sp.max_depth = cfg->max_depth;
        sp.time_limit = cfg->time_limit;
        sp.node_limit = cfg->node_limit;
        sp.tt_bits = cfg->tt_bits;
        sp.policy_ordering = cfg->policy_ordering != 0;
        sp.policy_max_ply = cfg->policy_max_ply;
        sp.policy_topk = cfg->policy_topk;
        sp.policy_prune_min_depth = cfg->policy_prune_min_depth;
        sp.policy_prune_max_ply = cfg->policy_prune_max_ply;
        sp.policy_order_weight = cfg->policy_order_weight;
        sp.uncertainty_ext = cfg->uncertainty_ext != 0;
        sp.entropy_thresh = cfg->entropy_thresh;
        sp.uncertainty_max_ext = cfg->uncertainty_max_ext;
        sp.uncertainty_max_ply = cfg->uncertainty_max_ply;
        sp.verify_enabled = cfg->verify_enabled != 0;
        sp.verify_extra_depth = cfg->verify_extra_depth;
        sp.verify_entropy_thresh = cfg->verify_entropy_thresh;
        sp.verify_disagreement_thresh = cfg->verify_disagreement_thresh;
        sp.refine_root_moves = cfg->refine_root_moves;
        sp.root_refine_margin = cfg->root_refine_margin;
        sp.use_lmr = cfg->use_lmr != 0;
        sp.check_extension = cfg->check_extension != 0;
    }
    nz::SearchResult r = nz::search_position(pos, w, sp);
    if (out) {
        out->best_move = r.best_move;
        out->score = r.score;
        out->depth = r.depth;
        out->verify_extra = r.verify_extra;
        out->elapsed = r.elapsed;
        out->nodes = r.nodes;
        out->n_root = r.n_root;
        out->root_entropy = r.root_entropy;
        out->root_disagreement = r.root_disagreement;
        out->root_uncertainty = r.root_uncertainty;
        int nr = r.n_root < 256 ? r.n_root : 256;
        for (int i = 0; i < nr; ++i) {
            out->root_moves[i] = r.root_moves[i];
            out->root_scores[i] = r.root_scores[i];
        }
    }
    return 0;
}

int nz_gumbel_search(const char* fen, int mode, int top_k, int sims, float cpuct,
                     float gumbel_scale, unsigned long long seed, int* best_move_out,
                     int* n_candidates_out, int* moves_out, float* priors_out, float* probs_out,
                     float* q_out, float* entropy_out, int* sims_used_out) {
    const auto& w = nz::W();
    if (!w.loaded()) return -1;
    nz::Position pos;
    if (!nz::set_fen(pos, fen)) return -1;
    std::vector<float> acc(2 * w.H);
    nz::acc_refresh(w, pos, acc.data());
    nz::GumbelParams gp;
    gp.mode = mode;
    gp.top_k = top_k;
    gp.sims = sims;
    gp.cpuct = cpuct;
    gp.gumbel_scale = gumbel_scale;
    gp.seed = seed;
    nz::GumbelResult r = nz::gumbel_root_search(pos, w, acc.data(), gp);
    if (best_move_out) *best_move_out = r.best_move;
    if (n_candidates_out) *n_candidates_out = r.n_children;
    if (entropy_out) *entropy_out = r.root_entropy;
    if (sims_used_out) *sims_used_out = r.sims_used;
    int n = r.n_children < 256 ? r.n_children : 256;
    for (int i = 0; i < n; ++i) {
        if (moves_out) moves_out[i] = r.moves[i];
        if (priors_out) priors_out[i] = r.priors[i];
        if (probs_out) probs_out[i] = r.visit_probs[i];
        if (q_out) q_out[i] = r.q_values[i];
    }
    return 0;
}

}  // extern "C"
