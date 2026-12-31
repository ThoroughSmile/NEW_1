#include "inference/cpu/qwen35_executor.hpp"
#include "inference/cpu/llama_cpp_runtime.hpp"
#include "inference/cpu/qwen35_mtp.hpp"
#include "inference/cpu/cpu_thread_pool.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <span>
#include <utility>
#include <vector>

namespace {

bool parse_count(std::string_view value, std::size_t& result) {
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size()
        || parsed == 0 || parsed > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    result = static_cast<std::size_t>(parsed);
    return true;
}

std::uint32_t greedy_token(std::span<const float> logits) {
    if (logits.empty()) throw std::runtime_error("Model returned an empty vocabulary logit vector.");
    std::size_t best_index = 0;
    float best_value = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float value = logits[i];
        if (std::isnan(value)) throw std::runtime_error("Model logits contain NaN.");
        if (value > best_value) {
            best_value = value;
            best_index = i;
        }
    }
    if (!std::isfinite(best_value)) {
        throw std::runtime_error("Model logits contain no finite candidate token.");
    }
    return static_cast<std::uint32_t>(best_index);
}

} // namespace

int main(int argc, char** argv) {
    const bool use_mtp = argc >= 4 && std::string_view(argv[argc - 1]) == "--mtp";
    const int positional_argc = argc - (use_mtp ? 1 : 0);
    if (positional_argc < 3 || positional_argc > 6) {
        std::cerr << "Usage: inference_generate <model.gguf> <prompt> [max_new_tokens=64] [prompt_repetitions=1] [benchmark_forward_steps=0] [--mtp]\n";
        return 2;
    }

    std::size_t max_new_tokens = 64;
    if (positional_argc >= 4 && !parse_count(argv[3], max_new_tokens)) {
        std::cerr << "max_new_tokens must be a positive integer.\n";
        return 2;
    }
    std::size_t prompt_repetitions = 1;
    if (positional_argc >= 5
        && (!parse_count(argv[4], prompt_repetitions) || prompt_repetitions > 1024U)) {
        std::cerr << "prompt_repetitions must be between 1 and 1024.\n";
        return 2;
    }
    std::size_t benchmark_forward_steps = 0;
    if (positional_argc == 6 && !parse_count(argv[5], benchmark_forward_steps)) {
        std::cerr << "benchmark_forward_steps must be a positive integer when supplied.\n";
        return 2;
    }
    const auto decode_steps = benchmark_forward_steps > 0
        ? benchmark_forward_steps
        : max_new_tokens;
    if (use_mtp && benchmark_forward_steps > 0) {
        std::cerr << "--mtp uses greedy generation and cannot be combined with benchmark_forward_steps.\n";
        return 2;
    }

    try {
        using Clock = std::chrono::steady_clock;
        const auto load_started = Clock::now();
        auto model = use_mtp
            ? inference::Qwen35Model::load(argv[1])
            : inference::Qwen35Model::load_metadata(argv[1]);
        std::unique_ptr<inference::LlamaCppModel> upstream_model;
        if (!use_mtp) {
            upstream_model = inference::LlamaCppModel::load(argv[1]);
        }
        const auto load_finished = Clock::now();

        constexpr std::size_t first_release_context = 4096;
        const auto context_started = Clock::now();
        std::unique_ptr<inference::LlamaCppExecutionContext> upstream_context;
        std::unique_ptr<inference::Qwen35MtpGreedyGenerator> mtp_generator;
        if (use_mtp) {
            mtp_generator = std::make_unique<inference::Qwen35MtpGreedyGenerator>(
                model->weights(), model->config(), first_release_context);
        } else {
            upstream_context = std::make_unique<inference::LlamaCppExecutionContext>(
                *upstream_model, first_release_context);
        }
        const auto context_finished = Clock::now();

        std::string prompt_text(argv[2]);
        if (prompt_repetitions > 1U) {
            const std::string one_prompt = prompt_text;
            if (!one_prompt.empty()
                && prompt_repetitions > prompt_text.max_size() / one_prompt.size()) {
                throw std::length_error("Repeated prompt text exceeds the supported string size.");
            }
            prompt_text.clear();
            prompt_text.reserve(one_prompt.size() * prompt_repetitions + prompt_repetitions - 1U);
            for (std::size_t repetition = 0; repetition < prompt_repetitions; ++repetition) {
                if (repetition != 0) prompt_text.push_back(' ');
                prompt_text += one_prompt;
            }
        }
        const auto formatted = model->tokenizer().format_user_prompt(prompt_text);
        const auto prompt_tokens = model->tokenizer().encode(
            formatted, model->tokenizer().metadata_adds_bos(), true);
        if (prompt_tokens.empty()) {
            throw std::runtime_error("Prompt tokenization returned no input tokens.");
        }
        if (decode_steps > first_release_context
            || prompt_tokens.size() > first_release_context - decode_steps) {
            throw std::length_error("Prompt plus requested generation exceeds the 4096-token first-release context.");
        }
        std::cerr << "PROMPT_TOKEN_IDS=";
        for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
            if (i) std::cerr << ',';
            std::cerr << prompt_tokens[i];
        }
        std::cerr << '\n';

        struct GenerationSample {
            double prefill_ms{};
            double decode_ms{};
            double model_decode_ms{};
            std::size_t decode_forward_steps{};
            std::size_t mtp_draft_proposals{};
            std::size_t mtp_accepted_drafts{};
            std::size_t mtp_zero_accept_rounds{};
            std::size_t mtp_one_accept_rounds{};
            std::size_t mtp_two_accept_rounds{};
            std::size_t mtp_verify_batches{};
            std::size_t mtp_anchor_forwards{};
            std::size_t mtp_recovery_forwards{};
            std::size_t mtp_accepted_prefix_replay_tokens{};
            std::vector<std::uint32_t> output_tokens;
            inference::LinearKernelProfileMap prefill_profile;
            inference::LinearKernelProfileMap decode_profile;
        };
        const auto milliseconds = [](Clock::time_point begin, Clock::time_point end) {
            return std::chrono::duration<double, std::milli>(end - begin).count();
        };
        const auto generate_once = [&]() {
            GenerationSample sample;
            model->weights().reset_kernel_profile();
            if (mtp_generator) {
                const auto generated = mtp_generator->generate(
                    prompt_tokens, decode_steps,
                    [&](std::uint32_t token) {
                        return model->tokenizer().is_end_of_turn(token);
                    });
                sample.prefill_ms = generated.prefill_ms;
                sample.decode_ms = generated.decode_ms;
                sample.output_tokens = generated.tokens;
                sample.mtp_draft_proposals = generated.draft_proposals;
                sample.mtp_accepted_drafts = generated.accepted_draft_tokens;
                sample.mtp_zero_accept_rounds = generated.zero_accept_rounds;
                sample.mtp_one_accept_rounds = generated.one_accept_rounds;
                sample.mtp_two_accept_rounds = generated.two_accept_rounds;
                sample.mtp_verify_batches = generated.target_verify_batches;
                sample.mtp_anchor_forwards = generated.target_anchor_forwards;
                sample.mtp_recovery_forwards = generated.target_recovery_forwards;
                sample.mtp_accepted_prefix_replay_tokens =
                    generated.predictor_accepted_prefix_replay_tokens;
                return sample;
            }

            upstream_context->reset();
            const auto prefill_started = Clock::now();
            std::span<const float> logits;
            if (benchmark_forward_steps > 0) {
                // The reference TG comparator does not request logits for
                // prompt or decode steps; this path mirrors that behavior.
                upstream_context->evaluate_tokens(prompt_tokens);
            } else {
                logits = upstream_context->forward_tokens_view(prompt_tokens);
            }
            const auto prefill_finished = Clock::now();
            sample.prefill_ms = milliseconds(prefill_started, prefill_finished);
            sample.prefill_profile = model->weights().kernel_profile();

            model->weights().reset_kernel_profile();
            sample.output_tokens.reserve(decode_steps);
            const auto decode_started = Clock::now();
            for (std::size_t generated = 0; generated < decode_steps; ++generated) {
                const auto next = benchmark_forward_steps > 0
                    ? prompt_tokens[generated % prompt_tokens.size()]
                    : greedy_token(logits);
                if (benchmark_forward_steps == 0
                    && model->tokenizer().is_end_of_turn(next)) {
                    break;
                }
                sample.output_tokens.push_back(next);

                // One pinned llama.cpp forward call is measured per TG step.
                const bool run_forward = benchmark_forward_steps > 0
                    || generated + 1U < decode_steps;
                if (run_forward) {
                    if (benchmark_forward_steps > 0) {
                        upstream_context->evaluate_token(next);
                        ++sample.decode_forward_steps;
                    } else {
                        const auto forward_started = Clock::now();
                        logits = upstream_context->forward_token_view(next);
                        const auto forward_finished = Clock::now();
                        sample.model_decode_ms += milliseconds(forward_started, forward_finished);
                        ++sample.decode_forward_steps;
                    }
                }
            }
            const auto decode_finished = Clock::now();
            sample.decode_ms = milliseconds(decode_started, decode_finished);
            if (benchmark_forward_steps > 0) {
                // Match the reference's timer around its complete 32-step loop.
                sample.model_decode_ms = milliseconds(decode_started, decode_finished);
            }
            sample.decode_profile = model->weights().kernel_profile();
            return sample;
        };

        // One warmup primes CPU workers, compiles backend pipelines and uploads
        // any persistent Vulkan projection weights before timed repetitions.
        (void)generate_once();
        const auto vulkan_after_warmup = model->weights().vulkan_linear_stats();
        constexpr std::size_t benchmark_repetitions = 5;
        std::vector<GenerationSample> samples;
        samples.reserve(benchmark_repetitions);
        for (std::size_t repetition = 0; repetition < benchmark_repetitions; ++repetition) {
            samples.push_back(generate_once());
        }

        const auto& output_tokens = samples.front().output_tokens;
        if (output_tokens.empty()) {
            throw std::runtime_error("The benchmark prompt produced no output tokens.");
        }
        for (const auto& sample : samples) {
            if (sample.output_tokens != output_tokens) {
                throw std::runtime_error("Greedy model output changed between identical benchmark repetitions.");
            }
        }

        const auto median = [](std::vector<double> values) {
            std::sort(values.begin(), values.end());
            return values[values.size() / 2U];
        };
        std::vector<double> prefill_samples;
        std::vector<double> decode_samples;
        std::vector<double> model_decode_samples;
        prefill_samples.reserve(samples.size());
        decode_samples.reserve(samples.size());
        model_decode_samples.reserve(samples.size());
        for (const auto& sample : samples) {
            prefill_samples.push_back(sample.prefill_ms);
            decode_samples.push_back(sample.decode_ms);
            model_decode_samples.push_back(sample.model_decode_ms);
        }
        const auto prefill_bounds = std::minmax_element(prefill_samples.begin(), prefill_samples.end());
        const auto decode_bounds = std::minmax_element(decode_samples.begin(), decode_samples.end());
        const double prefill_min_ms = *prefill_bounds.first;
        const double prefill_max_ms = *prefill_bounds.second;
        const double decode_min_ms = *decode_bounds.first;
        const double decode_max_ms = *decode_bounds.second;
        const double prefill_ms = median(std::move(prefill_samples));
        const double decode_ms = median(std::move(decode_samples));
        const double model_decode_ms = median(std::move(model_decode_samples));
        const auto output_token_count = output_tokens.size();
        const auto decode_forward_steps = samples.front().decode_forward_steps;
        for (const auto& sample : samples) {
            if (sample.decode_forward_steps != decode_forward_steps) {
                throw std::runtime_error("Decode forward-step count changed between benchmark repetitions.");
            }
        }
        const double tokens_per_second = decode_ms > 0.0
            ? static_cast<double>(output_token_count) * 1000.0 / decode_ms
            : 0.0;
        const double model_tokens_per_second = model_decode_ms > 0.0
            ? static_cast<double>(decode_forward_steps) * 1000.0 / model_decode_ms
            : 0.0;
        const auto& first_sample = samples.front();
        const double mtp_acceptance_rate = first_sample.mtp_draft_proposals > 0U
            ? static_cast<double>(first_sample.mtp_accepted_drafts)
                / static_cast<double>(first_sample.mtp_draft_proposals)
            : 0.0;

        std::string response;
        for (const auto token : output_tokens) {
            const std::vector<std::uint32_t> piece{token};
            response += model->tokenizer().decode(piece, true);
        }
        std::cout << response << '\n';
        std::cerr << "GENERATED_TOKEN_IDS=";
        for (std::size_t i = 0; i < output_tokens.size(); ++i) {
            if (i != 0U) std::cerr << ',';
            std::cerr << output_tokens[i];
        }
        std::cerr << '\n';

        std::map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>> gguf_type_stats;
        for (const auto& tensor : model->gguf().file.tensors) {
            auto& stats = gguf_type_stats[tensor.ggml_type];
            ++stats.first;
            if (tensor.byte_size) stats.second += *tensor.byte_size;
        }
        for (const auto& [type, stats] : gguf_type_stats) {
            std::cerr << "GGUF_TYPE_" << type << "_" << inference::get_ggml_type_name(type)
                      << "_TENSORS=" << stats.first << '\n'
                      << "GGUF_TYPE_" << type << "_ENCODED_BYTES=" << stats.second << '\n';
        }
        std::cerr << std::fixed << std::setprecision(3)
                  << "MODEL_LOAD_MS=" << milliseconds(load_started, load_finished) << '\n'
                  << "CONTEXT_INIT_MS=" << milliseconds(context_started, context_finished) << '\n'
                  << "PROMPT_TOKENS=" << prompt_tokens.size() << '\n'
                  << "PROMPT_REPETITIONS=" << prompt_repetitions << '\n'
                  << "BENCHMARK_WARMUP_RUNS=1" << '\n'
                  << "BENCHMARK_REPETITIONS=" << benchmark_repetitions << '\n'
                  << "PREFILL_MS=" << prefill_ms << '\n'
                  << "PREFILL_MS_MIN=" << prefill_min_ms << '\n'
                  << "PREFILL_MS_MAX=" << prefill_max_ms << '\n'
                  << "OUTPUT_TOKENS=" << output_token_count << '\n'
                  << "DECODE_MS=" << decode_ms << '\n'
                  << "DECODE_MS_MIN=" << decode_min_ms << '\n'
                  << "DECODE_MS_MAX=" << decode_max_ms << '\n'
                  << "OUTPUT_TOKENS_PER_SECOND=" << tokens_per_second << '\n'
                  << "DECODE_FORWARD_STEPS=" << decode_forward_steps << '\n'
                  << "MODEL_DECODE_MS=" << model_decode_ms << '\n'
                  << "MODEL_DECODE_TOKENS_PER_SECOND=" << model_tokens_per_second << '\n'
                  << "MTP_ENABLED=" << (use_mtp ? 1 : 0) << '\n'
                  << "MTP_DRAFT_PROPOSALS=" << first_sample.mtp_draft_proposals << '\n'
                  << "MTP_ACCEPTED_DRAFT_TOKENS=" << first_sample.mtp_accepted_drafts << '\n'
                  << "MTP_DRAFT_ACCEPTANCE_RATE=" << mtp_acceptance_rate << '\n'
                  << "MTP_ZERO_ACCEPT_ROUNDS=" << first_sample.mtp_zero_accept_rounds << '\n'
                  << "MTP_ONE_ACCEPT_ROUNDS=" << first_sample.mtp_one_accept_rounds << '\n'
                  << "MTP_TWO_ACCEPT_ROUNDS=" << first_sample.mtp_two_accept_rounds << '\n'
                  << "MTP_TARGET_VERIFY_BATCHES=" << first_sample.mtp_verify_batches << '\n'
                  << "MTP_TARGET_ANCHOR_FORWARDS=" << first_sample.mtp_anchor_forwards << '\n'
                  << "MTP_TARGET_RECOVERY_FORWARDS=" << first_sample.mtp_recovery_forwards << '\n'
                  << "MTP_ACCEPTED_PREFIX_REPLAY_TOKENS=" << first_sample.mtp_accepted_prefix_replay_tokens << '\n'
                  << "DECODED_F32_WEIGHT_CACHE_BYTES=" << model->weights().decoded_bytes() << '\n'
                  << "DECODED_F32_WEIGHT_TENSOR_COUNT=" << model->weights().cached_tensor_count() << '\n'
                  << "CPU_WORKER_POOL_SIZE=" << (upstream_context
                      ? upstream_context->cpu_threads()
                      : inference::CpuThreadPool::instance().concurrency()) << '\n'
                  << "CPU_EXECUTION_BACKEND="
                  << (upstream_context ? "pinned-llama.cpp" : "custom-mtp-experimental") << '\n'
                  << "LLAMA_CPP_PINNED_REVISION=d0a75b311e636c2aee571ba7ef0b555a60370523" << '\n';
        for (const auto& [type, totals] : model->weights().decoded_cache_by_ggml_type()) {
            std::cerr << "DECODED_CACHE_TYPE_" << type << "_" << inference::get_ggml_type_name(type)
                      << "_TENSORS=" << totals.first << '\n'
                      << "DECODED_CACHE_TYPE_" << type << "_BYTES=" << totals.second << '\n';
        }

        const auto write_kernel_profile = [&](std::string_view phase, bool decode_phase) {
            struct Aggregate {
                std::uint32_t ggml_type{0};
                std::uint64_t calls{0};
                std::uint64_t elapsed_nanoseconds{0};
                std::uint64_t logical_encoded_bytes{0};
            };
            std::map<std::string, Aggregate, std::less<>> aggregate;
            for (const auto& sample : samples) {
                const auto& profile = decode_phase ? sample.decode_profile : sample.prefill_profile;
                for (const auto& [name, entry] : profile) {
                    auto& total = aggregate[name];
                    total.ggml_type = entry.ggml_type;
                    total.calls += entry.calls;
                    total.elapsed_nanoseconds += entry.elapsed_nanoseconds;
                    total.logical_encoded_bytes += entry.logical_encoded_bytes;
                }
            }

            std::vector<std::pair<std::string, Aggregate>> ordered(
                aggregate.begin(), aggregate.end());
            std::sort(ordered.begin(), ordered.end(), [](const auto& left, const auto& right) {
                return left.second.elapsed_nanoseconds > right.second.elapsed_nanoseconds;
            });
            std::cerr << "KERNEL_PROFILE_PHASE=" << phase << '\n'
                      << "KERNEL_PROFILE_MEASURED_RUNS=" << samples.size() << '\n';
            for (const auto& [name, total] : ordered) {
                const double average_us = static_cast<double>(total.elapsed_nanoseconds)
                    / static_cast<double>(samples.size()) / 1000.0;
                const double average_mib = static_cast<double>(total.logical_encoded_bytes)
                    / static_cast<double>(samples.size()) / (1024.0 * 1024.0);
                std::cerr << "KERNEL_PROFILE_TENSOR=" << name
                          << " TYPE=" << total.ggml_type << "_"
                          << inference::get_ggml_type_name(total.ggml_type)
                          << " CALLS_PER_RUN=" << (total.calls / samples.size())
                          << " AVG_US_PER_RUN=" << average_us
                          << " LOGICAL_ENCODED_MIB_PER_RUN=" << average_mib << '\n';
            }
        };
        const auto vulkan_after_benchmark = model->weights().vulkan_linear_stats();
        const auto vulkan_delta = [](std::uint64_t current, std::uint64_t previous) {
            return current >= previous ? current - previous : current;
        };
        const auto vulkan_measured_activation_upload_bytes = vulkan_delta(
            vulkan_after_benchmark.activation_upload_bytes,
            vulkan_after_warmup.activation_upload_bytes);
        const auto vulkan_measured_activation_upload_ns = vulkan_delta(
            vulkan_after_benchmark.activation_upload_nanoseconds,
            vulkan_after_warmup.activation_upload_nanoseconds);
        const auto vulkan_measured_readback_bytes = vulkan_delta(
            vulkan_after_benchmark.output_readback_bytes,
            vulkan_after_warmup.output_readback_bytes);
        const auto vulkan_measured_submissions = vulkan_delta(
            vulkan_after_benchmark.graph_submissions,
            vulkan_after_warmup.graph_submissions);
        const auto vulkan_measured_matrix_calls = vulkan_delta(
            vulkan_after_benchmark.matrix_calls,
            vulkan_after_warmup.matrix_calls);
        const auto vulkan_measured_compute_ns = vulkan_delta(
            vulkan_after_benchmark.matrix_compute_nanoseconds,
            vulkan_after_warmup.matrix_compute_nanoseconds);
        const auto vulkan_measured_readback_ns = vulkan_delta(
            vulkan_after_benchmark.matrix_readback_nanoseconds,
            vulkan_after_warmup.matrix_readback_nanoseconds);
        const auto vulkan_measured_skipped = vulkan_delta(
            vulkan_after_benchmark.unsupported_or_skipped_calls,
            vulkan_after_warmup.unsupported_or_skipped_calls);
        const auto vulkan_measured_failures = vulkan_delta(
            vulkan_after_benchmark.failed_calls,
            vulkan_after_warmup.failed_calls);

        std::cerr << "VULKAN_COMPILED=" << (vulkan_after_benchmark.compiled ? 1 : 0) << '\n'
                  << "VULKAN_AVAILABLE=" << (vulkan_after_benchmark.available ? 1 : 0) << '\n'
                  << "VULKAN_DISABLED_AFTER_ERROR=" << (vulkan_after_benchmark.disabled_after_error ? 1 : 0) << '\n'
                  << "VULKAN_DEVICE=" << vulkan_after_benchmark.device_name << '\n'
                  << "VULKAN_DEVICE_CLASS=" << vulkan_after_benchmark.device_class << '\n'
                  << "VULKAN_MINIMUM_BATCH_SIZE=" << vulkan_after_benchmark.minimum_batch_size << '\n'
                  << "VULKAN_DIAGNOSTIC=" << vulkan_after_benchmark.diagnostic << '\n'
                  << "VULKAN_WEIGHT_CACHE_LIMIT_BYTES=" << vulkan_after_benchmark.weight_cache_limit_bytes << '\n'
                  << "VULKAN_WEIGHT_CACHED_BYTES=" << vulkan_after_benchmark.cached_weight_bytes << '\n'
                  << "VULKAN_WEIGHT_UPLOAD_BYTES_TOTAL=" << vulkan_after_benchmark.weight_upload_bytes << '\n'
                  << "VULKAN_WEIGHT_UPLOAD_MS_TOTAL="
                  << static_cast<double>(vulkan_after_benchmark.weight_upload_nanoseconds) / 1.0e6 << '\n'
                  << "VULKAN_MEASURED_GRAPH_SUBMISSIONS=" << vulkan_measured_submissions << '\n'
                  << "VULKAN_MEASURED_MATRIX_CALLS=" << vulkan_measured_matrix_calls << '\n'
                  << "VULKAN_MEASURED_ACTIVATION_UPLOAD_BYTES=" << vulkan_measured_activation_upload_bytes << '\n'
                  << "VULKAN_MEASURED_ACTIVATION_UPLOAD_MS="
                  << static_cast<double>(vulkan_measured_activation_upload_ns) / 1.0e6 << '\n'
                  << "VULKAN_MEASURED_OUTPUT_READBACK_BYTES=" << vulkan_measured_readback_bytes << '\n'
                  << "VULKAN_MEASURED_GRAPH_COMPUTE_MS="
                  << static_cast<double>(vulkan_measured_compute_ns) / 1.0e6 << '\n'
                  << "VULKAN_MEASURED_READBACK_MS="
                  << static_cast<double>(vulkan_measured_readback_ns) / 1.0e6 << '\n'
                  << "VULKAN_MEASURED_SKIPPED_CALLS=" << vulkan_measured_skipped << '\n'
                  << "VULKAN_MEASURED_FAILED_CALLS=" << vulkan_measured_failures << '\n';

        const bool kernel_profiling_enabled = !samples.front().decode_profile.empty();
        std::cerr << "KERNEL_PROFILE_ENABLED=" << (kernel_profiling_enabled ? 1 : 0) << '\n';
        if (kernel_profiling_enabled) {
            write_kernel_profile("PREFILL", false);
            write_kernel_profile("DECODE", true);
        }

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Inference failed: " << error.what() << '\n';
        return 1;
    }
}
