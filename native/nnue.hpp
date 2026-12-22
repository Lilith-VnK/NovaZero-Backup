// NovaZero native NNUE: incremental half-king accumulator, SIMD dense forward pass,
// WDL and legal-move policy heads (Lc0 1858 policy index).
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "board.hpp"

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace nz {

constexpr int NUM_FEATURES = 40960;
constexpr int NUM_FEATURES_PADDED = 40961;
constexpr int NUM_FEATURES_V2 = 41600;
constexpr int NUM_FEATURES_V2_PADDED = 41601;
constexpr int NUM_POLICY = 1858;

struct NNUEWeights {
    int H = 0, H2 = 0;
    int n_features = NUM_FEATURES_PADDED;
    std::vector<float> emb;    // [n_features, H] (40961 legacy or 41601 with shared PSQT)
    std::vector<float> b0;     // [H]
    std::vector<float> w1;     // [H, H2]
    std::vector<float> b1;     // [H2]
    std::vector<float> w_wdl;  // [H2, 3] (single-expert) or first expert
    std::vector<float> b_wdl;  // [3]
    std::vector<float> w_pol;  // [H2, 1858]
    std::vector<float> b_pol;  // [1858]
    // Phase-conditioned WDL experts (Phase 9). Empty = single shared head.
    // Expert selection uses total non-king material points (P=1 N/B=3 R=5 Q=9),
    // matching novazero/phase_signal.py.
    std::vector<std::vector<float>> w_wdl_experts;  // [E][H2, 3]
    std::vector<std::vector<float>> b_wdl_experts;  // [E][3]
    // Phase 9 soft gate (first two experts): material feature -> hidden -> sigmoid mixing weight.
    // For >2 experts, material routing hard-selects experts 2..E-1 and gates only experts 0/1,
    // matching novazero/model.py and novazero/model_eval.py.
    std::vector<float> w_gate0, b_gate0, w_gate2;
    float b_gate2 = 0.0f;
    static constexpr int kMaxMaterial = 78;
    static constexpr int kMaxExperts = 19;
    bool gated() const { return !w_gate2.empty() && !b_gate0.empty(); }
    int n_wdl_experts() const { return (int)w_wdl_experts.size(); }
    static int expert_cut_point(int cut_index, int n_experts) {
        static const int kPieceEdges[3] = {22, 44, 62};
        if (cut_index < 3) return kPieceEdges[cut_index];
        int buckets = n_experts - 3;
        int k = cut_index - 2;
        return kPieceEdges[2] + (k * (kMaxMaterial - kPieceEdges[2])) / buckets;
    }
    static int material_expert(int material, int n_experts) {
        if (n_experts <= 1) return 0;
        int n_cuts = n_experts - 1;
        for (int i = 0; i < n_cuts; ++i) {
            if (material <= expert_cut_point(i, n_experts)) return i;
        }
        return n_experts - 1;
    }
    bool loaded() const { return H > 0 && H2 > 0; }
    bool use_psqt() const { return n_features >= NUM_FEATURES_V2; }
};

inline NNUEWeights& W() {
    static NNUEWeights w;
    return w;
}

inline NNUEWeights& W2() {
    static NNUEWeights w;
    return w;
}

// ---------- policy index tables (match novazero/encoding.py) ----------
struct PolicyTables {
    int pair_idx[64][64];
    int promo_idx[64][64][3];  // suffix order q, r, b
    PolicyTables() {
        for (int f = 0; f < 64; ++f)
            for (int t = 0; t < 64; ++t) {
                pair_idx[f][t] = -1;
                promo_idx[f][t][0] = promo_idx[f][t][1] = promo_idx[f][t][2] = -1;
            }
        auto reachable = [](int f, int t) {
            if (f == t) return false;
            int df = std::abs((f & 7) - (t & 7));
            int dr = std::abs((f >> 3) - (t >> 3));
            return (df == 1 && dr == 2) || (df == 2 && dr == 1) || df == 0 || dr == 0 || df == dr;
        };
        int idx = 0;
        for (int f = 0; f < 64; ++f)
            for (int t = 0; t < 64; ++t)
                if (reachable(f, t)) pair_idx[f][t] = idx++;
        for (int f = 48; f < 56; ++f)
            for (int t = 56; t < 64; ++t)
                if (std::abs((f & 7) - (t & 7)) <= 1)
                    for (int k = 0; k < 3; ++k) promo_idx[f][t][k] = idx++;
    }
};

inline const PolicyTables& PT() {
    static PolicyTables t;
    return t;
}

inline int move_policy_index(const Position& pos, int m) {
    int frm = move_from(m), to = move_to(m), prom = move_prom(m);
    int flip = pos.turn == WHITE ? 0 : 56;
    int piece = pos.board[frm];
    if (piece < 0) piece = -piece;
    int fc = frm ^ flip;
    int tc;
    if (piece == KING && std::abs((to & 7) - (frm & 7)) == 2) {
        int rook = (to & 7) > (frm & 7) ? frm + 3 : frm - 4;
        tc = rook ^ flip;
    } else {
        tc = to ^ flip;
        if (prom == QUEEN) return PT().promo_idx[fc][tc][0];
        if (prom == ROOK) return PT().promo_idx[fc][tc][1];
        if (prom == BISHOP) return PT().promo_idx[fc][tc][2];
    }
    return PT().pair_idx[fc][tc];
}

// ---------- feature helpers ----------
// v2 models (with PSQT) use contiguous opponent slots 5..9; legacy v1 models kept
// the original 6..10 layout they were trained with.
inline int feature_index(const NNUEWeights& w, int persp, int ksq_actual, int sq, int p) {
    int flip = persp == 1 ? 56 : 0;
    int own = persp == 0 ? 1 : -1;
    int color = p > 0 ? 1 : -1;
    int pt = p > 0 ? p : -p;
    int slot = (color == own ? 0 : (w.use_psqt() ? 5 : 6)) + (pt - 1);
    return ((ksq_actual ^ flip) * 640 + slot * 64 + (sq ^ flip));
}

inline int psqt_feature_index(int persp, int sq, int p) {
    int flip = persp == 1 ? 56 : 0;
    int own = persp == 0 ? 1 : -1;
    int color = p > 0 ? 1 : -1;
    int pt = p > 0 ? p : -p;
    int slot = (color == own ? 0 : 5) + (pt - 1);
    return NUM_FEATURES + slot * 64 + (sq ^ flip);
}

inline void acc_add_row(float* dst, const float* row, int H, float sign) {
#ifdef __AVX2__
    __m256 vs = _mm256_set1_ps(sign);
    int h = 0;
    for (; h + 8 <= H; h += 8) {
        __m256 d = _mm256_loadu_ps(dst + h);
        __m256 r = _mm256_loadu_ps(row + h);
        _mm256_storeu_ps(dst + h, _mm256_fmadd_ps(vs, r, d));
    }
    for (; h < H; ++h) dst[h] += sign * row[h];
#else
    for (int h = 0; h < H; ++h) dst[h] += sign * row[h];
#endif
}

inline void acc_add_feature(const NNUEWeights& w, float* acc2, int feat, float sign) {
    if (feat < 0 || feat >= w.n_features - 1) return;
    const float* row = w.emb.data() + (size_t)feat * w.H;
    acc_add_row(acc2, row, w.H, sign);
    acc_add_row(acc2 + w.H, row, w.H, sign);
}

inline void acc_add_feature_row(const NNUEWeights& w, float* dst, int feat, float sign) {
    if (feat < 0 || feat >= w.n_features - 1) return;
    acc_add_row(dst, w.emb.data() + (size_t)feat * w.H, w.H, sign);
}

inline void acc_add_feature_persp(const NNUEWeights& w, float* acc2, int persp, int feat, float sign) {
    if (feat < 0 || feat >= w.n_features - 1) return;
    const float* row = w.emb.data() + (size_t)feat * w.H;
    acc_add_row(acc2 + persp * w.H, row, w.H, sign);
}

inline void acc_refresh(const NNUEWeights& w, const Position& pos, float* acc2) {
    int H = w.H;
    std::memcpy(acc2, w.b0.data(), sizeof(float) * H);
    std::memcpy(acc2 + H, w.b0.data(), sizeof(float) * H);
    for (int c = 0; c < 2; ++c) {
        float* dst = acc2 + c * H;
        int ksq = pos.king_sq[c];
        for (int sq = 0; sq < 64; ++sq) {
            int p = pos.board[sq];
            if (!p) continue;
            int pt = p > 0 ? p : -p;
            if (pt == KING) continue;
            acc_add_feature_row(w, dst, feature_index(w, c, ksq, sq, p), 1.0f);
            if (w.use_psqt()) {
                acc_add_feature_row(w, dst, psqt_feature_index(c, sq, p), 1.0f);
            }
        }
    }
}

// Apply the board change oldp -> newp to the accumulator pair incrementally.
inline void acc_apply_delta(const NNUEWeights& w, const Position& oldp, const Position& newp, float* acc2) {
    if (oldp.king_sq[0] != newp.king_sq[0] || oldp.king_sq[1] != newp.king_sq[1]) {
        acc_refresh(w, newp, acc2);
        return;
    }
    int H = w.H;
    for (int c = 0; c < 2; ++c) {
        float* dst = acc2 + c * H;
        int ksq = newp.king_sq[c];
        for (int sq = 0; sq < 64; ++sq) {
            int old_b = oldp.board[sq], new_b = newp.board[sq];
            if (old_b == new_b) continue;
            if (old_b) {
                int pt = old_b > 0 ? old_b : -old_b;
                if (pt != KING) {
                    acc_add_feature_row(w, dst, feature_index(w, c, ksq, sq, old_b), -1.0f);
                    if (w.use_psqt()) {
                        acc_add_feature_row(w, dst, psqt_feature_index(c, sq, old_b), -1.0f);
                    }
                }
            }
            if (new_b) {
                int pt = new_b > 0 ? new_b : -new_b;
                if (pt != KING) {
                    acc_add_feature_row(w, dst, feature_index(w, c, ksq, sq, new_b), 1.0f);
                    if (w.use_psqt()) {
                        acc_add_feature_row(w, dst, psqt_feature_index(c, sq, new_b), 1.0f);
                    }
                }
            }
        }
    }
}

// ---------- forward pass ----------
inline void ev_hidden(const NNUEWeights& w, const float* acc2, int persp, float* h2) {
    int H = w.H, H2 = w.H2;
    const float* a = acc2 + persp * H;
#ifdef __AVX2__
    for (int j = 0; j < H2; j += 8) {
        int n = H2 - j < 8 ? H2 - j : 8;
        if (n == 8) {
            _mm256_storeu_ps(h2 + j, _mm256_loadu_ps(w.b1.data() + j));
        } else {
            for (int k = 0; k < n; ++k) h2[j + k] = w.b1[j + k];
        }
    }
    for (int h = 0; h < H; ++h) {
        float z = a[h];
        if (z < 0.0f) z = 0.0f;
        else if (z > 1.0f) z = 1.0f;
        if (z == 0.0f) continue;
        __m256 vz = _mm256_set1_ps(z);
        const float* row = w.w1.data() + (size_t)h * H2;
        int j = 0;
        for (; j + 8 <= H2; j += 8) {
            __m256 acc = _mm256_loadu_ps(h2 + j);
            __m256 r = _mm256_loadu_ps(row + j);
            _mm256_storeu_ps(h2 + j, _mm256_fmadd_ps(vz, r, acc));
        }
        for (; j < H2; ++j) h2[j] += z * row[j];
    }
#else
    for (int j = 0; j < H2; ++j) h2[j] = w.b1[j];
    for (int h = 0; h < H; ++h) {
        float z = a[h];
        if (z < 0.0f) z = 0.0f;
        else if (z > 1.0f) z = 1.0f;
        if (z == 0.0f) continue;
        const float* row = w.w1.data() + (size_t)h * H2;
        for (int j = 0; j < H2; ++j) h2[j] += z * row[j];
    }
#endif
    for (int j = 0; j < H2; ++j) {
        if (h2[j] < 0.0f) h2[j] = 0.0f;
        else if (h2[j] > 1.0f) h2[j] = 1.0f;
    }
}

inline int position_material(const Position& pos) {
    // Total non-king material points, matching novazero/phase_signal.py.
    // Board encoding: positive white, negative black, magnitude = piece type (1..6).
    static const int val[7] = {0, 1, 3, 3, 5, 9, 0};
    int m = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int p = pos.board[sq];
        if (p != 0) m += val[p < 0 ? -p : p];
    }
    return m;
}

constexpr int MAX_MATERIAL = 78;  // 2 * (8*1 + 2*3 + 2*5 + 9), matches phase_signal.py

inline void wdl_logits_from_head(const NNUEWeights& w, const float* w_wdl, const float* b_wdl,
                                 const float* h2, float logits[3]) {
    logits[0] = b_wdl[0];
    logits[1] = b_wdl[1];
    logits[2] = b_wdl[2];
    int H2 = w.H2;
    for (int j = 0; j < H2; ++j) {
        float v = h2[j];
        logits[0] += v * w_wdl[j * 3 + 0];
        logits[1] += v * w_wdl[j * 3 + 1];
        logits[2] += v * w_wdl[j * 3 + 2];
    }
}

inline void softmax3(const float logits[3], float out[3]) {
    float m = logits[0];
    if (logits[1] > m) m = logits[1];
    if (logits[2] > m) m = logits[2];
    float e0 = std::exp(logits[0] - m), e1 = std::exp(logits[1] - m), e2 = std::exp(logits[2] - m);
    float s = e0 + e1 + e2;
    out[0] = e0 / s;
    out[1] = e1 / s;
    out[2] = e2 / s;
}

inline void ev_wdl_from_hidden_expert(const NNUEWeights& w, int expert, int material,
                                      const float* h2, float out[3]) {
    int E = w.n_wdl_experts();
    float logits[3];
    if (E > 0) {
        if (expert < 0 || expert >= E) expert = 0;
        wdl_logits_from_head(w, w.w_wdl_experts[expert].data(), w.b_wdl_experts[expert].data(),
                             h2, logits);
    } else {
        wdl_logits_from_head(w, w.w_wdl.data(), w.b_wdl.data(), h2, logits);
    }
    if (w.gated() && E >= 2 && (E == 2 || expert < 2)) {
        // Matches novazero/model_eval.py gate: sigmoid(ReLU([gf]*w_gate0 + b_gate0) @ w_gate2 + b_gate2)
        float gf = 2.0f * (float)material / (float)MAX_MATERIAL - 1.0f;
        int G = (int)w.b_gate0.size();
        if (G > (int)w.w_gate0.size()) G = (int)w.w_gate0.size();
        if (G > (int)w.w_gate2.size()) G = (int)w.w_gate2.size();
        float acc = w.b_gate2;
        for (int j = 0; j < G; ++j) {
            float p = gf * w.w_gate0[j] + w.b_gate0[j];
            if (p < 0.0f) p = 0.0f;
            acc += p * w.w_gate2[j];
        }
        float g = 1.0f / (1.0f + std::exp(-acc));
        float l0[3], l1[3];
        wdl_logits_from_head(w, w.w_wdl_experts[0].data(), w.b_wdl_experts[0].data(), h2, l0);
        wdl_logits_from_head(w, w.w_wdl_experts[1].data(), w.b_wdl_experts[1].data(), h2, l1);
        for (int k = 0; k < 3; ++k) logits[k] = g * l0[k] + (1.0f - g) * l1[k];
    }
    softmax3(logits, out);
}

inline void ev_wdl_from_hidden(const NNUEWeights& w, const float* h2, int material, float out[3]) {
    int E = w.n_wdl_experts();
    int expert = E > 0 ? NNUEWeights::material_expert(material, E) : 0;
    ev_wdl_from_hidden_expert(w, expert, material, h2, out);
}

inline void ev_wdl(const NNUEWeights& w, const float* acc2, int persp, int material, float out[3]) {
    float h2[1024];
    ev_hidden(w, acc2, persp, h2);
    ev_wdl_from_hidden(w, h2, material, out);
}

inline void ev_hidden_position(const NNUEWeights& w, const Position& pos, const float* acc2, float* h2) {
    int persp = pos.turn == WHITE ? 0 : 1;
    ev_hidden(w, acc2, persp, h2);
}

inline float policy_logit(const NNUEWeights& w, const float* h2, int pol_idx) {
    int H2 = w.H2;
    const float* row = w.w_pol.data() + (size_t)pol_idx * H2;
    float s = w.b_pol[pol_idx];
    for (int j = 0; j < H2; ++j) s += h2[j] * row[j];
    return s;
}

inline float cp_from_wdl(const float wdl[3]) {
    float e = wdl[0] + 0.5f * wdl[1];
    if (e < 0.002f) e = 0.002f;
    if (e > 0.998f) e = 0.998f;
    return 400.0f * std::log10(e / (1.0f - e));
}

}  // namespace nz
