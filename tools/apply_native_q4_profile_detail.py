#!/usr/bin/env python3
"""Add compile-time-only IQ4_NL weight-decode and DOT4 timing to the pinned AVX2 TU."""
from pathlib import Path
import sys

if len(sys.argv) != 4:
    raise SystemExit(
        "Usage: apply_native_q4_profile_detail.py <q4_dot4.h> <q4_dot4_simd.inl> <q4_dot4_avx2.cpp>"
    )

header_path, simd_path, avx2_path = map(Path, sys.argv[1:])
for path in (header_path, simd_path, avx2_path):
    if not path.is_file():
        raise SystemExit(f"Missing pinned source file: {path}")

header = header_path.read_text(encoding="utf-8")
if "struct Q4Dot4NlProfile {" not in header:
    include_anchor = "#pragma once\n"
    namespace_anchor = "namespace qwen35x::cpu {\n"
    if header.count(include_anchor) != 1 or header.count(namespace_anchor) != 1:
        raise SystemExit("Unexpected q4_dot4.h structure; refusing to patch.")
    header = header.replace(include_anchor, include_anchor + "\n#include <cstdint>\n", 1)
    declaration = """namespace qwen35x::cpu {
struct Q4Dot4NlProfile {
    std::uint64_t weight_decode_sampled_ns{0};
    std::uint64_t dot4_compute_sampled_ns{0};
    std::uint64_t sample_count{0};
    std::uint64_t sample_interval_blocks{4096};
};
void q4_dot4_nl_profile_reset() noexcept;
Q4Dot4NlProfile q4_dot4_nl_profile_snapshot() noexcept;
"""
    header = header.replace(namespace_anchor, declaration, 1)
header_path.write_text(header, encoding="utf-8", newline="\n")

simd = simd_path.read_text(encoding="utf-8")
marker = "// QWEN35X_Q4_NL_PROFILE_HOOKS"
if marker not in simd:
    include_anchor = "#include <utility>\n"
    namespace_anchor = "namespace qwen35x::cpu::detail {\n"
    tile_anchor = """      const auto weights = load_weights<NL, shift_after_dot>(matrix[block]);
      (accumulate<NL, shift_after_dot, Token>(weights, vectors, blocks, block, accumulators[Token]), ...);
"""
    for anchor, label in (
        (include_anchor, "utility include"),
        (namespace_anchor, "detail namespace"),
        (tile_anchor, "IQ4_NL weight decode and DOT4 accumulation"),
    ):
        if simd.count(anchor) != 1:
            raise SystemExit(f"Expected one {label} anchor; found {simd.count(anchor)}.")

    simd = simd.replace(
        include_anchor,
        include_anchor + """#if defined(QWEN35X_PROFILE_Q4_NL)
#include <atomic>
#include <chrono>
#endif
""",
        1,
    )
    counters = """// QWEN35X_Q4_NL_PROFILE_HOOKS
#if defined(QWEN35X_PROFILE_Q4_NL)
namespace {
constexpr std::uint64_t q4_nl_sample_interval_blocks = 4096;
std::atomic<std::uint64_t> q4_nl_weight_decode_sampled_ns{0};
std::atomic<std::uint64_t> q4_nl_dot4_compute_sampled_ns{0};
std::atomic<std::uint64_t> q4_nl_sample_count{0};
thread_local std::uint64_t q4_nl_profile_block_counter = 0;
}
namespace qwen35x::cpu {
void q4_dot4_nl_profile_reset() noexcept {
    q4_nl_weight_decode_sampled_ns.store(0, std::memory_order_relaxed);
    q4_nl_dot4_compute_sampled_ns.store(0, std::memory_order_relaxed);
    q4_nl_sample_count.store(0, std::memory_order_relaxed);
}
Q4Dot4NlProfile q4_dot4_nl_profile_snapshot() noexcept {
    return {
        q4_nl_weight_decode_sampled_ns.load(std::memory_order_relaxed),
        q4_nl_dot4_compute_sampled_ns.load(std::memory_order_relaxed),
        q4_nl_sample_count.load(std::memory_order_relaxed),
        q4_nl_sample_interval_blocks,
    };
}
}
#endif
"""
    simd = simd.replace(namespace_anchor, counters + namespace_anchor, 1)
    timed = """#if defined(QWEN35X_PROFILE_Q4_NL)
      if constexpr (NL && sizeof...(Token) == 4) {
        const bool sample_block =
            ((q4_nl_profile_block_counter++ & (q4_nl_sample_interval_blocks - 1)) == 0);
        if (sample_block) {
          const auto decode_start = std::chrono::steady_clock::now();
          const auto weights = load_weights<NL, shift_after_dot>(matrix[block]);
          const auto decode_end = std::chrono::steady_clock::now();
          (accumulate<NL, shift_after_dot, Token>(weights, vectors, blocks, block, accumulators[Token]), ...);
          const auto dot4_end = std::chrono::steady_clock::now();
          q4_nl_weight_decode_sampled_ns.fetch_add(
              static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                  decode_end - decode_start).count()), std::memory_order_relaxed);
          q4_nl_dot4_compute_sampled_ns.fetch_add(
              static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                  dot4_end - decode_end).count()), std::memory_order_relaxed);
          q4_nl_sample_count.fetch_add(1, std::memory_order_relaxed);
        } else {
          const auto weights = load_weights<NL, shift_after_dot>(matrix[block]);
          (accumulate<NL, shift_after_dot, Token>(weights, vectors, blocks, block, accumulators[Token]), ...);
        }
      } else
#endif
      {
        const auto weights = load_weights<NL, shift_after_dot>(matrix[block]);
        (accumulate<NL, shift_after_dot, Token>(weights, vectors, blocks, block, accumulators[Token]), ...);
      }
"""
    simd = simd.replace(tile_anchor, timed, 1)
    simd_path.write_text(simd, encoding="utf-8", newline="\n")

avx2 = avx2_path.read_text(encoding="utf-8")
if "QWEN35X_PROFILE_Q4_NL" not in avx2:
    anchor = '#define DOT4_DPBUSD\n#include "q4_dot4_simd.inl"\n'
    if avx2.count(anchor) != 1:
        raise SystemExit("Could not find the unique AVX2 q4_dot4_simd include anchor.")
    avx2 = avx2.replace(
        anchor,
        '#define DOT4_DPBUSD\n#define QWEN35X_PROFILE_Q4_NL 1\n#include "q4_dot4_simd.inl"\n',
        1,
    )
avx2_path.write_text(avx2, encoding="utf-8", newline="\n")
print("Native IQ4_NL weight-decode / DOT4 diagnostic hooks applied to the AVX2 translation unit.")
