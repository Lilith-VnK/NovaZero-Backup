// NovaZero MCTS/PUCT self-play: Dirichlet root noise, temperature move sampling,
// visit-distribution policy targets, WDL value from the native NNUE evaluator.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "nnue.hpp"
#include "search.hpp"

namespace nz {

struct MCTSNode {
    int move = 0;
    int parent = -1;
    int first_child = -1;
    int next_sibling = -1;
    int n_children = 0;
    float prior = 0.0f;
    int visits = 0;
    float value_sum = 0.0f;
    bool expanded = false;
    bool terminal = false;
    float terminal_value = 0.0f;
};

struct SelfPlayParams {
    int num_games = 4;
    int sims = 32;
    float cpuct = 1.5f;
    float dirichlet_alpha = 0.3f;
    float dirichlet_eps = 0.25f;
    int temp_moves = 6;
    float temperature = 1.0f;
    int max_plies = 80;
    uint64_t seed = 1;
    int threads = 1;
    std::string start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
};

struct MCTSTree {
    std::vector<MCTSNode> nodes;
    std::vector<int> move_buf;
};

inline void mcts_expand(MCTSTree& tree, int node_idx, const Position& pos, const float* acc2,
                        const NNUEWeights& w) {
    MCTSNode& node = tree.nodes[node_idx];
    if (node.expanded) return;
    node.expanded = true;
    int moves[256];
    int n = legal_moves(pos, moves);
    if (n == 0) {
        node.terminal = true;
        node.terminal_value = in_check(pos, pos.turn) ? -1.0f : 0.0f;
        return;
    }
    float h2[1024];
    int persp = pos.turn == WHITE ? 0 : 1;
    ev_hidden(w, acc2, persp, h2);
    float logits[256];
    float max_logit = -1e30f;
    for (int i = 0; i < n; ++i) {
        int pi = move_policy_index(pos, moves[i]);
        float lg = policy_logit(w, h2, pi);
        logits[i] = lg;
        if (lg > max_logit) max_logit = lg;
    }
    float sum = 0.0f;
    float probs[256];
    for (int i = 0; i < n; ++i) {
        probs[i] = std::exp(logits[i] - max_logit);
        sum += probs[i];
    }
    int base_child = (int)tree.nodes.size();
    int prev = -1;
    for (int i = 0; i < n; ++i) {
        MCTSNode child;
        child.move = moves[i];
        child.parent = node_idx;
        child.prior = probs[i] / sum;
        int idx = (int)tree.nodes.size();
        tree.nodes.push_back(child);
        if (prev < 0) {
            tree.nodes[node_idx].first_child = idx;
        } else {
            tree.nodes[prev].next_sibling = idx;
        }
        prev = idx;
    }
    tree.nodes[node_idx].n_children = n;
    (void)base_child;
}

inline void mcts_add_dirichlet_noise(MCTSTree& tree, int root_idx, const SelfPlayParams& p,
                                     std::mt19937_64& rng) {
    int c = tree.nodes[root_idx].first_child;
    if (c < 0) return;
    int n = 0;
    for (int i = c; i >= 0; i = tree.nodes[i].next_sibling) n++;
    if (n <= 0) return;
    std::gamma_distribution<float> gamma(p.dirichlet_alpha, 1.0f);
    float noise[256];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        noise[i] = gamma(rng);
        sum += noise[i];
    }
    if (sum <= 0.0f) return;
    int i = 0;
    for (int idx = c; idx >= 0; idx = tree.nodes[idx].next_sibling, ++i) {
        float eps = p.dirichlet_eps;
        tree.nodes[idx].prior = (1.0f - eps) * tree.nodes[idx].prior + eps * (noise[i] / sum);
    }
}

inline int mcts_select_child(const MCTSTree& tree, int node_idx, float cpuct) {
    const MCTSNode& node = tree.nodes[node_idx];
    float sqrt_n = std::sqrt((float)node.visits);
    int best = -1;
    float best_score = -1e30f;
    for (int c = node.first_child; c >= 0; c = tree.nodes[c].next_sibling) {
        const MCTSNode& ch = tree.nodes[c];
        float q = ch.visits > 0 ? ch.value_sum / ch.visits : 0.0f;
        float u = cpuct * ch.prior * sqrt_n / (1.0f + ch.visits);
        // parent chooses move maximizing its own value = -q
        float score = -q + u;
        if (score > best_score) {
            best_score = score;
            best = c;
        }
    }
    return best;
}

// Run one simulation from the root; root must be expanded. forced_child >= 0 forces the root move.
inline void mcts_simulate(MCTSTree& tree, const NNUEWeights& w, const Position& root_pos,
                          const float* root_acc, const SelfPlayParams& p, int forced_child = -1) {
    int H = w.H;
    int node = 0;
    Position pos = root_pos;
    std::vector<float> buf_a(2 * H), buf_b(2 * H);
    std::memcpy(buf_a.data(), root_acc, sizeof(float) * 2 * H);
    float* cur = buf_a.data();
    float* nxt = buf_b.data();
    if (forced_child >= 0) {
        int m = tree.nodes[forced_child].move;
        Position old = pos;
        Undo u;
        make_move(pos, m, u);
        std::memcpy(nxt, cur, sizeof(float) * 2 * H);
        acc_apply_delta(w, old, pos, nxt);
        std::swap(cur, nxt);
        node = forced_child;
    }
    while (true) {
        MCTSNode& nd = tree.nodes[node];
        if (!nd.expanded) break;
        if (nd.terminal) break;
        int child = mcts_select_child(tree, node, p.cpuct);
        if (child < 0) break;
        int m = tree.nodes[child].move;
        Position old = pos;
        Undo u;
        make_move(pos, m, u);
        std::memcpy(nxt, cur, sizeof(float) * 2 * H);
        acc_apply_delta(w, old, pos, nxt);
        std::swap(cur, nxt);
        node = child;
    }
    float value;
    MCTSNode& leaf = tree.nodes[node];
    if (leaf.terminal) {
        value = leaf.terminal_value;
    } else {
        if (!leaf.expanded) {
            mcts_expand(tree, node, pos, cur, w);
            MCTSNode& ex = tree.nodes[node];
            if (ex.terminal) {
                value = ex.terminal_value;
            } else {
                int persp = pos.turn == WHITE ? 0 : 1;
                float wdl[3];
                ev_wdl(w, cur, persp, position_material(pos), wdl);
                value = 2.0f * (wdl[0] + 0.5f * wdl[1]) - 1.0f;
                if (value > 1.0f) value = 1.0f;
                if (value < -1.0f) value = -1.0f;
            }
        } else {
            // already expanded but not terminal: should be handled in loop; safeguard
            int persp = pos.turn == WHITE ? 0 : 1;
            float wdl[3];
            ev_wdl(w, cur, persp, position_material(pos), wdl);
            value = 2.0f * (wdl[0] + 0.5f * wdl[1]) - 1.0f;
        }
    }
    float v = value;
    int cur_node = node;
    while (cur_node >= 0) {
        tree.nodes[cur_node].visits++;
        tree.nodes[cur_node].value_sum += v;
        v = -v;
        cur_node = tree.nodes[cur_node].parent;
    }
}

struct GumbelParams {
    int top_k = 8;
    int sims = 64;
    float cpuct = 1.5f;
    float gumbel_scale = 1.0f;
    int mode = 1;  // 1 = Gumbel sequential halving, 0 = PUCT root baseline
    uint64_t seed = 1;
};

struct GumbelResult {
    int best_move = 0;
    int n_children = 0;
    int moves[256];
    float priors[256];
    float visit_probs[256];
    float q_values[256];
    int sims_used = 0;
    float root_entropy = 0.0f;
};

// Root search for the Gumbel/PUCT hybrid experiment.
inline GumbelResult gumbel_root_search(const Position& root, const NNUEWeights& w,
                                       const float* root_acc, const GumbelParams& gp) {
    GumbelResult out;
    MCTSTree tree;
    tree.nodes.reserve((size_t)gp.sims * 4 + 256);
    tree.nodes.push_back(MCTSNode{});
    tree.nodes[0].parent = -1;
    mcts_expand(tree, 0, root, root_acc, w);
    if (tree.nodes[0].terminal) return out;
    SelfPlayParams sp;
    sp.sims = gp.sims;
    sp.cpuct = gp.cpuct;
    int n = 0;
    int child_idx[256];
    for (int c = tree.nodes[0].first_child; c >= 0; c = tree.nodes[c].next_sibling) {
        if (n < 256) {
            child_idx[n] = c;
            out.moves[n] = tree.nodes[c].move;
            out.priors[n] = tree.nodes[c].prior;
        }
        ++n;
    }
    out.n_children = std::min(n, 256);
    n = out.n_children;
    if (n <= 0) return out;
    std::mt19937_64 rng(gp.seed);
    int gumbel_choice = -1;
    if (gp.mode == 0) {
        for (int s = 0; s < gp.sims; ++s) mcts_simulate(tree, w, root, root_acc, sp);
        out.sims_used = gp.sims;
    } else {
        const float eps = 1e-8f;
        float gscore[256];
        std::uniform_real_distribution<double> ud(1e-12, 1.0 - 1e-12);
        for (int i = 0; i < n; ++i) {
            double u = ud(rng);
            float g = (float)(-std::log(-std::log(u)));
            float logit = std::log(std::max(out.priors[i], eps));
            gscore[i] = logit + gp.gumbel_scale * g;
        }
        int active[256], na = n;
        for (int i = 0; i < n; ++i) active[i] = i;
        std::sort(active, active + na, [&](int a, int b) { return gscore[a] > gscore[b]; });
        int k = gp.top_k > 0 ? std::min(gp.top_k, na) : na;
        if (k < 1) k = 1;
        na = k;
        gumbel_choice = active[0];
        int sims_left = gp.sims;
        while (na > 1 && sims_left > 0) {
            int phases = 0;
            for (int m = na; m > 1; m = (m + 1) / 2) ++phases;
            if (phases < 1) phases = 1;
            int per = sims_left / (phases * na);
            if (per < 1) per = 1;
            if (per * na > sims_left) per = std::max(1, sims_left / na);
            for (int a = 0; a < na; ++a) {
                int ci = child_idx[active[a]];
                int reps = std::min(per, sims_left);
                for (int r = 0; r < reps; ++r) {
                    mcts_simulate(tree, w, root, root_acc, sp, ci);
                    --sims_left;
                }
                if (sims_left <= 0) break;
            }
            if (na == 1) break;
            float qmin = 1e30f, qmax = -1e30f;
            float qraw[256];
            for (int a = 0; a < na; ++a) {
                int ci = child_idx[active[a]];
                const MCTSNode& ch = tree.nodes[ci];
                float q = ch.visits > 0 ? -ch.value_sum / ch.visits : 0.0f;
                qraw[a] = q;
                if (q < qmin) qmin = q;
                if (q > qmax) qmax = q;
            }
            float span = qmax - qmin;
            float sel[256];
            for (int a = 0; a < na; ++a) {
                float qn = span > 1e-6f ? (qraw[a] - qmin) / span : 0.5f;
                sel[a] = gscore[active[a]] + qn;
            }
            int order[256];
            for (int a = 0; a < na; ++a) order[a] = a;
            std::sort(order, order + na, [&](int a, int b) { return sel[a] > sel[b]; });
            int keep = std::max(1, (na + 1) / 2);
            int new_active[256];
            for (int a = 0; a < keep; ++a) new_active[a] = active[order[a]];
            for (int a = 0; a < keep; ++a) active[a] = new_active[a];
            na = keep;
            gumbel_choice = active[0];
            if (sims_left <= 0) break;
        }
        out.sims_used = gp.sims - sims_left;
    }
    float total_visits = 0.0f;
    float probs[256];
    float ent = 0.0f;
    int best_i = 0;
    int best_visits = -1;
    for (int i = 0; i < n; ++i) {
        const MCTSNode& ch = tree.nodes[child_idx[i]];
        out.q_values[i] = ch.visits > 0 ? -ch.value_sum / ch.visits : 0.0f;
        probs[i] = (float)ch.visits;
        total_visits += probs[i];
        if (ch.visits > best_visits) {
            best_visits = ch.visits;
            best_i = i;
        }
    }
    if (total_visits <= 0.0f) {
        int bi = 0;
        float bp = -1e30f;
        for (int i = 0; i < n; ++i)
            if (out.priors[i] > bp) {
                bp = out.priors[i];
                bi = i;
            }
        out.best_move = out.moves[gumbel_choice >= 0 ? gumbel_choice : bi];
        float he = 0.0f;
        for (int i = 0; i < n; ++i) {
            out.visit_probs[i] = out.priors[i];
            if (out.priors[i] > 1e-12f) he -= out.priors[i] * std::log(out.priors[i]);
        }
        out.root_entropy = n > 1 ? he / std::log((float)n) : 0.0f;
        return out;
    }
    for (int i = 0; i < n; ++i) {
        out.visit_probs[i] = probs[i] / total_visits;
        if (out.visit_probs[i] > 1e-12f) ent -= out.visit_probs[i] * std::log(out.visit_probs[i]);
    }
    out.root_entropy = n > 1 ? ent / std::log((float)n) : 0.0f;
    out.best_move = out.moves[(gp.mode == 1 && gumbel_choice >= 0) ? gumbel_choice : best_i];
    return out;
}

struct SelfPlaySample {
    std::string fen;
    std::vector<std::pair<int, float>> policy;  // (policy index, visit prob)
    float result_white;                         // 1.0 white win, 0.5 draw, 0.0 black win
    int ply;
};

inline bool is_threefold(const std::vector<uint64_t>& hist, uint64_t h) {
    int count = 0;
    for (uint64_t x : hist)
        if (x == h) count++;
    return count >= 2;
}

inline std::string play_one_game(const NNUEWeights& w, const SelfPlayParams& p, int game_idx,
                                 uint64_t seed, std::vector<SelfPlaySample>& samples) {
    std::mt19937_64 rng(seed);
    Position pos;
    if (!set_fen(pos, p.start_fen)) return std::string();
    std::vector<float> root_acc(2 * w.H);
    acc_refresh(w, pos, root_acc.data());
    std::vector<uint64_t> hist;
    hist.push_back(pos.hash);
    std::string result_str = "0.5";
    float result_white = 0.5f;
    for (int ply = 0; ply < p.max_plies; ++ply) {
        int moves[256];
        int n = legal_moves(pos, moves);
        if (n == 0) {
            if (in_check(pos, pos.turn)) {
                result_white = pos.turn == WHITE ? 0.0f : 1.0f;
            } else {
                result_white = 0.5f;
            }
            break;
        }
        if (pos.halfmove >= 100 || is_threefold(hist, pos.hash)) {
            result_white = 0.5f;
            break;
        }
        MCTSTree tree;
        tree.nodes.reserve((size_t)p.sims * 8 + 64);
        tree.nodes.push_back(MCTSNode{});
        tree.nodes[0].parent = -1;
        float h2[1024];
        ev_hidden(w, root_acc.data(), pos.turn == WHITE ? 0 : 1, h2);
        // expand root
        mcts_expand(tree, 0, pos, root_acc.data(), w);
        if (tree.nodes[0].terminal) {
            result_white = 0.5f;
            break;
        }
        mcts_add_dirichlet_noise(tree, 0, p, rng);
        for (int s = 0; s < p.sims; ++s) {
            mcts_simulate(tree, w, pos, root_acc.data(), p);
        }
        // choose move
        int total_visits = 0;
        for (int c = tree.nodes[0].first_child; c >= 0; c = tree.nodes[c].next_sibling)
            total_visits += tree.nodes[c].visits;
        int chosen = -1;
        if (total_visits == 0) {
            // fallback: sample from priors
            double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            double acc = 0.0;
            for (int c = tree.nodes[0].first_child; c >= 0; c = tree.nodes[c].next_sibling) {
                acc += tree.nodes[c].prior;
                chosen = c;
                if (r <= acc) break;
            }
        } else if (ply < p.temp_moves) {
            // sample proportional to N^(1/temp)
            std::vector<std::pair<int, double>> probs;
            double sum = 0.0;
            for (int c = tree.nodes[0].first_child; c >= 0; c = tree.nodes[c].next_sibling) {
                double v = std::pow((double)tree.nodes[c].visits, 1.0 / p.temperature);
                probs.push_back({c, v});
                sum += v;
            }
            double r = std::uniform_real_distribution<double>(0.0, sum)(rng);
            double acc = 0.0;
            for (auto& pr : probs) {
                acc += pr.second;
                chosen = pr.first;
                if (r <= acc) break;
            }
        } else {
            int best_visits = -1;
            for (int c = tree.nodes[0].first_child; c >= 0; c = tree.nodes[c].next_sibling) {
                if (tree.nodes[c].visits > best_visits) {
                    best_visits = tree.nodes[c].visits;
                    chosen = c;
                }
            }
        }
        if (chosen < 0) break;
        int move = tree.nodes[chosen].move;
        SelfPlaySample sample;
        sample.fen = to_fen(pos);
        sample.ply = ply;
        double vsum = 0.0;
        for (int c = tree.nodes[0].first_child; c >= 0; c = tree.nodes[c].next_sibling)
            vsum += tree.nodes[c].visits;
        if (vsum > 0) {
            for (int c = tree.nodes[0].first_child; c >= 0; c = tree.nodes[c].next_sibling) {
                if (tree.nodes[c].visits > 0) {
                    int pi = move_policy_index(pos, tree.nodes[c].move);
                    sample.policy.push_back({pi, (float)(tree.nodes[c].visits / vsum)});
                }
            }
        } else {
            int pi = move_policy_index(pos, move);
            sample.policy.push_back({pi, 1.0f});
        }
        samples.push_back(std::move(sample));
        Position old = pos;
        Undo u;
        make_move(pos, move, u);
        acc_apply_delta(w, old, pos, root_acc.data());
        hist.push_back(pos.hash);
    }
    std::ostringstream ss;
    ss.precision(6);
    for (auto& s : samples) {
        ss << "{\"game\":" << game_idx << ",\"ply\":" << s.ply << ",\"fen\":\"" << s.fen
           << "\",\"result\":" << result_white << ",\"policy\":[";
        for (size_t i = 0; i < s.policy.size(); ++i) {
            if (i) ss << ',';
            ss << '[' << s.policy[i].first << ',' << s.policy[i].second << ']';
        }
        ss << "]}\n";
    }
    return ss.str();
}

inline int run_selfplay(const NNUEWeights& w, const SelfPlayParams& p, const std::string& out_path) {
    std::vector<std::string> outputs(p.num_games);
    int threads = p.threads < 1 ? 1 : p.threads;
    if (threads > p.num_games) threads = p.num_games;
    std::vector<int> result_counts(3, 0);
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int g = 0; g < p.num_games; ++g) {
        uint64_t seed = p.seed + (uint64_t)g * 0x9E3779B97F4A7C15ULL;
        std::vector<SelfPlaySample> samples;
        outputs[g] = play_one_game(w, p, g, seed, samples);
    }
    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) return -1;
    int total_samples = 0;
    for (auto& s : outputs) {
        fout << s;
        for (char c : s)
            if (c == '\n') total_samples++;
    }
    fout.close();
    return total_samples;
}

}  // namespace nz
