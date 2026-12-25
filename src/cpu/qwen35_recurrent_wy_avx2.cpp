#include "inference/cpu/qwen35_recurrent.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <vector>

namespace inference {
namespace {

constexpr std::size_t kD = 128U;
constexpr std::size_t kChunk = 32U;
constexpr std::size_t kWideN = 2U * kD;
constexpr float kMinLogDecay = -23.025850929940457F; // log(1e-10)

struct WyScratch {
    std::vector<float> q, k, v;
    std::vector<float> log_gamma, gamma, beta;
    std::vector<float> a, t, p;
    std::vector<float> x, y;
    std::vector<float> fused_a, fused_c;
    std::vector<float> u_corr, state_t, state_a, k_end;
    std::vector<float> projected, output_inter;

    WyScratch()
        : q(kChunk * kD), k(kChunk * kD), v(kChunk * kD),
          log_gamma(kChunk), gamma(kChunk), beta(kChunk),
          a(kChunk * kChunk), t(kChunk * kChunk), p(kChunk * kChunk),
          x(kChunk * kWideN), y(kChunk * kWideN),
          fused_a(2U * kChunk * kD), fused_c(2U * kChunk * kD),
          u_corr(kChunk * kD), state_t(kD * kD),
          state_a(kD * kChunk), k_end(kChunk * kD),
          projected(kChunk * kD), output_inter(kChunk * kD) {}
};

inline float dot128(const float* lhs, const float* rhs) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (std::size_t i = 0; i < kD; i += 32U) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(lhs + i),
                             _mm256_loadu_ps(rhs + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(lhs + i + 8U),
                             _mm256_loadu_ps(rhs + i + 8U), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(lhs + i + 16U),
                             _mm256_loadu_ps(rhs + i + 16U), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(lhs + i + 24U),
                             _mm256_loadu_ps(rhs + i + 24U), s3);
    }
    const __m256 sum = _mm256_add_ps(
        _mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 half = _mm_add_ps(_mm256_castps256_ps128(sum),
                             _mm256_extractf128_ps(sum, 1));
    half = _mm_hadd_ps(half, half);
    half = _mm_hadd_ps(half, half);
    return _mm_cvtss_f32(half);
}

// AVX2 SGEMM microkernel: 4 output rows x 16 output columns.
// A, B, and C are row-major. With accumulate=true, C += A*B.
void sgemm_4x16(
    const float* a, std::size_t a_stride,
    const float* b, std::size_t b_stride,
    float* c, std::size_t c_stride,
    std::size_t m, std::size_t n, std::size_t k,
    bool accumulate) noexcept {
    for (std::size_t row = 0; row < m; row += 4U) {
        const std::size_t row_count = std::min<std::size_t>(4U, m - row);
        for (std::size_t col = 0; col < n; col += 16U) {
            __m256 acc[4][2];
            for (std::size_t r = 0; r < 4U; ++r) {
                for (std::size_t h = 0; h < 2U; ++h) {
                    acc[r][h] = _mm256_setzero_ps();
                }
            }

            for (std::size_t inner = 0; inner < k; ++inner) {
                const __m256 b0 = _mm256_loadu_ps(b + inner * b_stride + col);
                const __m256 b1 = _mm256_loadu_ps(b + inner * b_stride + col + 8U);
                for (std::size_t r = 0; r < row_count; ++r) {
                    const __m256 av = _mm256_set1_ps(a[(row + r) * a_stride + inner]);
                    acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
                    acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
                }
            }

            for (std::size_t r = 0; r < row_count; ++r) {
                float* destination = c + (row + r) * c_stride + col;
                if (accumulate) {
                    acc[r][0] = _mm256_add_ps(acc[r][0],
                                               _mm256_loadu_ps(destination));
                    acc[r][1] = _mm256_add_ps(acc[r][1],
                                               _mm256_loadu_ps(destination + 8U));
                }
                _mm256_storeu_ps(destination, acc[r][0]);
                _mm256_storeu_ps(destination + 8U, acc[r][1]);
            }
        }
    }
}

void sequential_chunk(
    std::span<const float> q, std::span<const float> k,
    std::span<const float> v, std::span<const float> gate,
    std::span<const float> beta, std::size_t head, std::size_t batch,
    std::size_t begin, std::size_t count, float* state,
    std::span<float> output) noexcept {
    alignas(32) float qv[kD], kv[kD], vv[kD], delta[kD];
    constexpr float scale = 1.0F / 11.313708498984761F;
    for (std::size_t token = begin; token < begin + count; ++token) {
        for (std::size_t d = 0; d < kD; ++d) {
            const std::size_t ix = (head * kD + d) * batch + token;
            qv[d] = q[ix];
            kv[d] = k[ix];
            vv[d] = v[ix];
        }
        const float decay = std::exp(gate[head * batch + token]);
        const float amount = beta[head * batch + token];
        for (std::size_t value = 0; value < kD; ++value) {
            const float* row = state + value * kD;
            float prediction = 0.0F;
            for (std::size_t key = 0; key < kD; ++key) {
                prediction += (row[key] * decay) * kv[key];
            }
            delta[value] = (vv[value] - prediction) * amount;
        }
        for (std::size_t value = 0; value < kD; ++value) {
            float* row = state + value * kD;
            float result = 0.0F;
            for (std::size_t key = 0; key < kD; ++key) {
                const float updated = row[key] * decay + kv[key] * delta[value];
                row[key] = updated;
                result += updated * qv[key];
            }
            output[(head * kD + value) * batch + token] = result * scale;
        }
    }
}

bool process_chunk(
    std::span<const float> q, std::span<const float> k,
    std::span<const float> v, std::span<const float> gate,
    std::span<const float> beta, std::size_t head, std::size_t batch,
    std::size_t begin, std::size_t actual_count, float* state,
    std::span<float> output, WyScratch& w) noexcept {
    std::fill(w.q.begin(), w.q.end(), 0.0F);
    std::fill(w.k.begin(), w.k.end(), 0.0F);
    std::fill(w.v.begin(), w.v.end(), 0.0F);
    std::fill(w.beta.begin(), w.beta.end(), 0.0F);
    std::fill(w.log_gamma.begin(), w.log_gamma.end(), 0.0F);
    std::fill(w.gamma.begin(), w.gamma.end(), 1.0F);

    float cumulative = 0.0F;
    for (std::size_t token = 0; token < actual_count; ++token) {
        const std::size_t source_token = begin + token;
        for (std::size_t d = 0; d < kD; ++d) {
            const std::size_t source = (head * kD + d) * batch + source_token;
            w.q[token * kD + d] = q[source];
            w.k[token * kD + d] = k[source];
            w.v[token * kD + d] = v[source];
        }
        w.beta[token] = beta[head * batch + source_token];
        cumulative += gate[head * batch + source_token];
        w.log_gamma[token] = cumulative;
        if (!std::isfinite(cumulative) || cumulative < kMinLogDecay
            || cumulative > 80.0F) {
            sequential_chunk(q, k, v, gate, beta, head, batch,
                             begin, actual_count, state, output);
            return true;
        }
        w.gamma[token] = std::exp(cumulative);
        if (!(w.gamma[token] > 0.0F) || !std::isfinite(w.gamma[token])) {
            sequential_chunk(q, k, v, gate, beta, head, batch,
                             begin, actual_count, state, output);
            return true;
        }
    }
    const float gamma_end = w.gamma[actual_count - 1U];

    // A[i,j] = beta_i * exp(G_i-G_j) * dot(k_i,k_j), strictly lower.
    std::fill(w.a.begin(), w.a.end(), 0.0F);
    for (std::size_t i = 0; i < actual_count; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            const float ratio = std::exp(w.log_gamma[i] - w.log_gamma[j]);
            if (!std::isfinite(ratio) || ratio > 1.0e8F) {
                sequential_chunk(q, k, v, gate, beta, head, batch,
                                 begin, actual_count, state, output);
                return true;
            }
            w.a[i * kChunk + j] =
                w.beta[i] * ratio * dot128(w.k.data() + i * kD,
                                          w.k.data() + j * kD);
        }
    }

    // Invert I+A by forward substitution. T is unit lower triangular.
    std::fill(w.t.begin(), w.t.end(), 0.0F);
    for (std::size_t i = 0; i < kChunk; ++i) {
        w.t[i * kChunk + i] = 1.0F;
        for (std::size_t j = 0; j < i; ++j) {
            float sum = 0.0F;
            for (std::size_t inner = j; inner < i; ++inner) {
                sum = std::fma(w.a[i * kChunk + inner],
                               w.t[inner * kChunk + j], sum);
            }
            w.t[i * kChunk + j] = -sum;
        }
    }

    // X = [ beta_j * gamma_j * k_j | beta_j * v_j ], Y = T*X.
    for (std::size_t token = 0; token < kChunk; ++token) {
        float* row = w.x.data() + token * kWideN;
        for (std::size_t d = 0; d < kD; ++d) {
            row[d] = w.beta[token] * w.gamma[token] * w.k[token * kD + d];
            row[kD + d] = w.beta[token] * w.v[token * kD + d];
        }
    }
    sgemm_4x16(w.t.data(), kChunk, w.x.data(), kWideN,
               w.y.data(), kWideN, kChunk, kWideN, kChunk, false);

    // W and gamma*Q are stacked so S_prev^T is read once by the fused GEMM.
    for (std::size_t token = 0; token < kChunk; ++token) {
        std::copy_n(w.y.data() + token * kWideN, kD,
                    w.fused_a.data() + token * kD);
        float* qrow = w.fused_a.data() + (kChunk + token) * kD;
        const float g = w.gamma[token];
        for (std::size_t d = 0; d < kD; ++d) {
            qrow[d] = g * w.q[token * kD + d];
        }
    }

    // S is [value][key], so transpose once to expose row-major S^T.
    for (std::size_t value = 0; value < kD; ++value) {
        const float* source = state + value * kD;
        for (std::size_t key = 0; key < kD; ++key) {
            w.state_t[key * kD + value] = source[key];
        }
    }
    sgemm_4x16(w.fused_a.data(), kD, w.state_t.data(), kD,
               w.fused_c.data(), kD, 2U * kChunk, kD, kD, false);

    // U_corr = U - W*S^T; O_inter = diag(gamma)*Q*S^T.
    for (std::size_t token = 0; token < kChunk; ++token) {
        const float* u = w.y.data() + token * kWideN + kD;
        const float* ws = w.fused_c.data() + token * kD;
        float* u_corr = w.u_corr.data() + token * kD;
        float* o_inter = w.output_inter.data() + token * kD;
        const float* qs = w.fused_c.data() + (kChunk + token) * kD;
        for (std::size_t d = 0; d < kD; ++d) {
            u_corr[d] = u[d] - ws[d];
            o_inter[d] = qs[d];
        }
    }

    // P[i,j] = exp(G_i-G_j) * dot(q_i,k_j), including the diagonal.
    std::fill(w.p.begin(), w.p.end(), 0.0F);
    for (std::size_t i = 0; i < actual_count; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const float ratio = std::exp(w.log_gamma[i] - w.log_gamma[j]);
            w.p[i * kChunk + j] =
                ratio * dot128(w.q.data() + i * kD, w.k.data() + j * kD);
        }
    }
    sgemm_4x16(w.p.data(), kChunk, w.u_corr.data(), kD,
               w.projected.data(), kD, kChunk, kD, kChunk, false);

    constexpr float output_scale = 1.0F / 11.313708498984761F;
    for (std::size_t token = 0; token < actual_count; ++token) {
        for (std::size_t value = 0; value < kD; ++value) {
            output[(head * kD + value) * batch + begin + token] =
                (w.output_inter[token * kD + value]
                 + w.projected[token * kD + value]) * output_scale;
        }
    }

    // S_new = gamma_end*S_prev + U_corr^T*K_end.
    // A is [value][token], B is [token][key], output is the state itself.
    for (std::size_t value = 0; value < kD; ++value) {
        for (std::size_t token = 0; token < kChunk; ++token) {
            w.state_a[value * kChunk + token] = w.u_corr[token * kD + value];
        }
    }
    for (std::size_t token = 0; token < kChunk; ++token) {
        const float ratio = std::exp(w.log_gamma[actual_count - 1U]
                                     - w.log_gamma[token]);
        for (std::size_t key = 0; key < kD; ++key) {
            w.k_end[token * kD + key] = ratio * w.k[token * kD + key];
        }
    }
    const __m256 gamma_scale = _mm256_set1_ps(gamma_end);
    for (std::size_t i = 0; i < kD * kD; i += 8U) {
        _mm256_storeu_ps(state + i,
                         _mm256_mul_ps(_mm256_loadu_ps(state + i), gamma_scale));
    }
    sgemm_4x16(w.state_a.data(), kChunk, w.k_end.data(), kD,
               state, kD, kD, kD, kChunk, true);
    return true;
}

void report_wy_use() noexcept {
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed)) {
        std::fputs("NEW1_GDN_WY_AVX2=active\n", stderr);
    }
}

} // namespace

bool qwen35_gated_delta_prefill_wy_avx2_unchecked(
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> gate,
    std::span<const float> beta,
    std::size_t batch_size,
    Qwen35GatedDeltaState& state,
    std::span<float> output) {
    if (state.dimension != kD || batch_size < kChunk
        || q.size() != state.heads * kD * batch_size
        || k.size() != q.size() || v.size() != q.size()
        || gate.size() != state.heads * batch_size
        || beta.size() != gate.size()
        || output.size() != q.size()) {
        return false;
    }

    auto& pool = CpuThreadPool::instance();
    pool.parallel_for(state.heads, 1U, [&](std::size_t first, std::size_t last) {
        WyScratch scratch;
        for (std::size_t head = first; head < last; ++head) {
            float* state_head = state.values.data() + head * kD * kD;
            for (std::size_t begin = 0; begin < batch_size; begin += kChunk) {
                const std::size_t count = std::min(kChunk, batch_size - begin);
                (void)process_chunk(q, k, v, gate, beta, head, batch_size,
                                    begin, count, state_head, output, scratch);
            }
        }
    });
    report_wy_use();
    return true;
}

} // namespace inference
