#!/usr/bin/env python3
"""Add a predecoded IQ4_NL AVX2 panel path for large prompt matmuls."""
from pathlib import Path
import sys

if len(sys.argv) != 2:
    raise SystemExit("Usage: apply_native_q4_nl_prefill_reuse.py <q4_dot4_simd.inl>")

source = Path(sys.argv[1])
if not source.is_file():
    raise SystemExit(f"Missing pinned Q4 DOT4 source: {source}")

text = source.read_text(encoding="utf-8")
marker = "// Native IQ4_NL predecoded panel reuse (prompt path only)."
required = (
    "struct ExpandedQ4NlBlockX8 {",
    "tile_nl_expanded",
    "if (blocks >= 32 && count >= 64 && rows >= 8)",
)
if marker in text:
    missing = [item for item in required if item not in text]
    if missing:
        raise SystemExit(f"IQ4_NL panel-reuse patch is partial; missing: {missing}")
    print("Native IQ4_NL AVX2 predecoded-panel reuse already applied.")
    raise SystemExit(0)

if "ExpandedQ4BlockX8 {" not in text or "#include <vector>" not in text:
    raise SystemExit(
        "The checked linear AVX2 panel patch must run before the IQ4_NL panel patch."
    )

helper_anchor = (
    "// 32-row x 1-token matvec reusing every activation broadcast and scale across\n"
    "// four 8-row panels with zero register spills on 16-YMM AVX2.\n"
)
dispatch_anchor = (
    "  // Keep weight panels hot while reusing each four-token activation across 16\n"
)
for anchor, label in ((helper_anchor, "helper insertion"), (dispatch_anchor, "NL dispatch insertion")):
    if text.count(anchor) != 1:
        raise SystemExit(f"Expected one source anchor for {label}; found {text.count(anchor)}.")

helper_code = r"""// Native IQ4_NL predecoded panel reuse (prompt path only).
// Keep the exact lookup-decoded byte values and FP32-converted row scales.
// This is a temporary AVX2 panel; the serialized Q4/H128 representation is untouched.
struct ExpandedQ4NlBlockX8 {
  float scales[8];
  std::uint8_t qs[256];
};
static_assert(sizeof(ExpandedQ4NlBlockX8) == 288);

DOT4_INLINE void expand_q4_nl_panel_block(
    const Q4_0BlockX8 &source, ExpandedQ4NlBlockX8 &destination) noexcept {
  const auto decoded = load_weights<true, false>(source);
  _mm256_storeu_ps(destination.scales, decoded.scales);
  for (std::size_t chunk = 0; chunk < 4; ++chunk) {
    _mm256_storeu_si256(
        reinterpret_cast<__m256i *>(destination.qs + (chunk * 2) * 32),
        decoded.lo[chunk]);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i *>(destination.qs + (chunk * 2 + 1) * 32),
        decoded.hi[chunk]);
  }
}

DOT4_INLINE Dot4Weights load_q4_nl_expanded_weights(
    const ExpandedQ4NlBlockX8 &source) noexcept {
  Dot4Weights result;
  for (std::size_t chunk = 0; chunk < 4; ++chunk) {
    result.lo[chunk] = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(source.qs + (chunk * 2) * 32));
    result.hi[chunk] = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(source.qs + (chunk * 2 + 1) * 32));
  }
  result.scales = _mm256_loadu_ps(source.scales);
  return result;
}

template <std::size_t... Token>
DOT4_INLINE void tile_nl_expanded(
    const ExpandedQ4NlBlockX8 *matrix, const Q8_0BlockX4 *vectors,
    float *output, std::size_t blocks, std::size_t stride,
    std::index_sequence<Token...>) noexcept {
  __m256 accumulators[sizeof...(Token)] = {
      ((void)Token, _mm256_setzero_ps())...};
  for (std::size_t block = 0; block < blocks; ++block) {
    // Decode is performed once when the row panel is prepared. Reuse the
    // same eight decoded vectors for each of the four activation rows.
    const auto weights = load_q4_nl_expanded_weights(matrix[block]);
    (accumulate<true, false, Token>(
         weights, vectors, blocks, block, accumulators[Token]), ...);
  }
  (_mm256_storeu_ps(output + Token * stride, accumulators[Token]), ...);
}
"""
text = text.replace(helper_anchor, helper_code + "\n" + helper_anchor, 1)

dispatch_code = r"""  if constexpr (NL) {
    // The nonlinear kernel previously decoded each eight-row weight block
    // again for every four-token tile. For large prefill, decode the panel
    // once and reuse it across eight four-token tiles (32 prompt vectors).
    // Small prompts, decode/matvec, and narrow K shapes retain the original path.
    if (blocks >= 32 && count >= 64 && rows >= 8) {
      constexpr std::size_t token_block = 32;
      std::vector<ExpandedQ4NlBlockX8> expanded(blocks);
      for (std::size_t tb = 0; tb < count; tb += token_block) {
        const std::size_t tend =
            tb + token_block < count ? tb + token_block : count;
        for (std::size_t r = 0; r < rows / 8; ++r) {
          for (std::size_t block = 0; block < blocks; ++block) {
            expand_q4_nl_panel_block(
                matrix[r * blocks + block], expanded[block]);
          }
          for (std::size_t token = tb; token + 4 <= tend; token += 4) {
            tile_nl_expanded(
                expanded.data(), vectors + (token / 4) * blocks,
                output + token * stride + r * 8, blocks, stride,
                std::make_index_sequence<4>{});
          }
        }
      }
      return;
    }
  }
"""
text = text.replace(dispatch_anchor, dispatch_code + dispatch_anchor, 1)

source.write_text(text, encoding="utf-8", newline="\n")
print("Native IQ4_NL AVX2 predecoded-panel reuse patch applied.")
