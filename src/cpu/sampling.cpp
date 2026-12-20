#include "inference/cpu/sampling.hpp"

#include <algorithm>
#include <cmath>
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

    std::vector<std::pair<float, std::uint32_t>> candidates;
    candidates.reserve(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (std::isnan(logits[i]) || logits[i] == std::numeric_limits<float>::infinity()) {
            throw std::invalid_argument("Logit vector contains NaN or positive infinity.");
        }
        if (logits[i] != -std::numeric_limits<float>::infinity()) {
            if (i > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("Vocabulary index exceeds the supported token ID range.");
            }
            candidates.emplace_back(logits[i], static_cast<std::uint32_t>(i));
        }
    }
    if (candidates.empty()) throw std::invalid_argument("All logits are negative infinity.");

    const auto descending = [](const auto& left, const auto& right) {
        if (left.first != right.first) return left.first > right.first;
        return left.second < right.second;
    };
    if (config.temperature == 0.0F) {
        const auto best = std::max_element(candidates.begin(), candidates.end(),
            [&descending](const auto& left, const auto& right) { return descending(right, left); });
        return best->second;
    }

    std::sort(candidates.begin(), candidates.end(), descending);
    if (config.top_k != 0 && candidates.size() > config.top_k) {
        candidates.resize(config.top_k);
    }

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
