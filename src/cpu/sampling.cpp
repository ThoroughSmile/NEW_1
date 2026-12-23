#include "inference/cpu/sampling.hpp"
#ifndef INFERENCE_ENABLE_LLAMA_BRICKS
#define INFERENCE_ENABLE_LLAMA_BRICKS 0
#endif
#if INFERENCE_ENABLE_LLAMA_BRICKS
#include "inference/cpu/llama_bricks.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace inference {

std::uint32_t sample_logits_f32(
    std::span<const float> logits,
    const SamplingConfig& config,
    std::mt19937_64& random) {
    if (logits.empty()) throw std::invalid_argument("Cannot sample from an empty logit vector.");
    if (!std::isfinite(config.temperature) || config.temperature < 0.0F) {
        throw std::invalid_argument("Sampling temperature must be finite and non-negative.");
    }
    if (!std::isfinite(config.top_p) || config.top_p <= 0.0F || config.top_p > 1.0F) {
        throw std::invalid_argument("Top-p must be in the interval (0, 1].");
    }

#if INFERENCE_ENABLE_LLAMA_BRICKS
    if (cpu_brick_backend(CpuBrick::Sampling) == CpuBrickBackend::LlamaCppCpu) {
        return llama_bricks_sample_logits_f32(
            logits, config.temperature, config.top_p, config.top_k, random);
    }
#endif

    // Greedy decoding only needs the maximum. Avoid constructing a
    // vocabulary-sized candidate vector for every generated token.
    if (config.temperature == 0.0F) {
        bool found = false;
        float best_logit = -std::numeric_limits<float>::infinity();
        std::uint32_t best_token = 0;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            const float value = logits[i];
            if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
                throw std::invalid_argument("Logit vector contains NaN or positive infinity.");
            }
            if (value == -std::numeric_limits<float>::infinity()) continue;
            if (i > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("Vocabulary index exceeds the supported token ID range.");
            }
            // Iteration is ascending and strict comparison preserves the
            // existing lower-token-ID tie break.
            if (!found || value > best_logit) {
                found = true;
                best_logit = value;
                best_token = static_cast<std::uint32_t>(i);
            }
        }
        if (!found) throw std::invalid_argument("All logits are negative infinity.");
        return best_token;
    }

    const auto descending = [](const auto& left, const auto& right) {
        if (left.first != right.first) return left.first > right.first;
        return left.second < right.second;
    };

    const bool bounded_top_k = config.top_k != 0 && config.top_k < logits.size();
    std::vector<std::pair<float, std::uint32_t>> candidates;
    candidates.reserve(bounded_top_k ? config.top_k : logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float value = logits[i];
        if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
            throw std::invalid_argument("Logit vector contains NaN or positive infinity.");
        }
        if (value == -std::numeric_limits<float>::infinity()) continue;
        if (i > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("Vocabulary index exceeds the supported token ID range.");
        }

        const std::pair<float, std::uint32_t> candidate{
            value, static_cast<std::uint32_t>(i)};
        if (!bounded_top_k) {
            candidates.push_back(candidate);
        } else if (candidates.size() < config.top_k) {
            candidates.push_back(candidate);
            // With this ordering, the heap root is the worst retained
            // candidate, making it cheap to reject lower-ranked vocabulary
            // entries as they are scanned.
            std::push_heap(candidates.begin(), candidates.end(), descending);
        } else if (descending(candidate, candidates.front())) {
            std::pop_heap(candidates.begin(), candidates.end(), descending);
            candidates.back() = candidate;
            std::push_heap(candidates.begin(), candidates.end(), descending);
        }
    }
    if (candidates.empty()) throw std::invalid_argument("All logits are negative infinity.");

    // At most top_k entries remain for the common sampled chat path. The
    // unbounded top-p path still sorts all finite candidates as required.
    std::sort(candidates.begin(), candidates.end(), descending);

    const double maximum = static_cast<double>(candidates.front().first);
    std::vector<double> probabilities;
    probabilities.reserve(candidates.size());
    double total = 0.0;
    for (const auto& [logit, token] : candidates) {
        (void)token;
        const double weight = std::exp(
            (static_cast<double>(logit) - maximum) / static_cast<double>(config.temperature));
        probabilities.push_back(weight);
        total += weight;
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        throw std::runtime_error("Sampling probability normalization failed.");
    }

    double retained_total = 0.0;
    std::size_t retained_count = 0;
    for (const double weight : probabilities) {
        retained_total += weight / total;
        ++retained_count;
        if (retained_total >= static_cast<double>(config.top_p)) break;
    }
    probabilities.resize(retained_count);
    double normalizer = 0.0;
    for (const double probability : probabilities) normalizer += probability;
    if (!(normalizer > 0.0) || !std::isfinite(normalizer)) {
        throw std::runtime_error("Top-p probability normalization failed.");
    }

    std::uniform_real_distribution<double> distribution(0.0, normalizer);
    const double target = distribution(random);
    double cumulative = 0.0;
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        cumulative += probabilities[i];
        if (target < cumulative || i + 1U == probabilities.size()) {
            return candidates[i].second;
        }
    }
    throw std::logic_error("Sampling did not select a token.");
}

} // namespace inference
