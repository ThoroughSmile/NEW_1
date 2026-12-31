from pathlib import Path
import sys

if len(sys.argv) != 2:
    raise SystemExit("Usage: apply_native_q4_prefill_panel_reuse.py <q4_dot4_simd.inl>")

source = Path(sys.argv[1])
if not source.is_file():
    raise SystemExit(f"Missing pinned Q4 DOT4 source: {source}")

text = source.read_text(encoding="utf-8")
if "struct ExpandedQ4BlockX8 {" in text:
    required = (
        "paired_tile_16x4_expanded",
        "if (blocks >= 64 && count >= 64 && rows >= 16)",
    )
    if all(item in text for item in required):
        print("Native Q4 AVX2 prefill panel reuse already applied.")
        raise SystemExit(0)
    raise SystemExit("Native Q4 panel patch is partially present; refusing to modify source.")

include_anchor = "#include <utility>\n"
helper_anchor = (
    "// 32-row x 1-token matvec reusing every activation broadcast and scale across\n"
    "// four 8-row panels with zero register spills on 16-YMM AVX2.\n"
)
dispatch_anchor = (
    "#if DOT4_AVX2\n"
    "  // Keep weight panels hot while reusing each four-token activation across 16\n"
)
for anchor, description in (
    (include_anchor, "include insertion"),
    (helper_anchor, "expanded kernel insertion"),
    (dispatch_anchor, "prefill dispatch insertion"),
):
    if text.count(anchor) != 1:
        raise SystemExit(
            f"Expected exactly one source anchor for {description}; found {text.count(anchor)}."
        )

text = text.replace(include_anchor, include_anchor + "#include <vector>\n", 1)
helper_code = r"""// Temporary prefill-only panel. Each byte keeps the original unsigned Q4
// code (0..15), but low/high nibbles are split into eight 4-value groups.
// One expanded 8-row K block is 272 bytes versus 144 bytes packed.
struct ExpandedQ4BlockX8 {
  std::uint16_t d[8];
  std::uint8_t qs[256];
};
static_assert(sizeof(ExpandedQ4BlockX8) == 272);

DOT4_INLINE void expand_q4_panel_block(
    const Q4_0BlockX8 &source, ExpandedQ4BlockX8 &destination) noexcept {
  std::memcpy(destination.d, source.d, sizeof(destination.d));
  const __m256i mask = _mm256_set1_epi8(15);
  for (std::size_t chunk = 0; chunk < 4; ++chunk) {
    const auto raw = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(source.qs + chunk * 32));
    const auto low = _mm256_and_si256(raw, mask);
    const auto high = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i *>(destination.qs + (chunk * 2) * 32), low);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i *>(destination.qs + (chunk * 2 + 1) * 32), high);
  }
}

// The 16-row x 4-token DOT4 tile consumes an expanded panel. The four-token
// output tile and integer correction are unchanged; the Q4 nibble split is
// paid once when the row panel is prepared, then reused for every four-token
// group in the same prefill window.
DOT4_INLINE void paired_tile_16x4_expanded(
    const ExpandedQ4BlockX8 *matrix, const Q8_0BlockX4 *vectors,
    float *output, std::size_t blocks, std::size_t stride) noexcept {
  __m256 sum0[4] = {
      _mm256_setzero_ps(), _mm256_setzero_ps(),
      _mm256_setzero_ps(), _mm256_setzero_ps()};
  __m256 sum1[4] = {
      _mm256_setzero_ps(), _mm256_setzero_ps(),
      _mm256_setzero_ps(), _mm256_setzero_ps()};
  const __m256i ones = _mm256_set1_epi16(1);
  for (std::size_t block = 0; block < blocks; ++block) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+m"(sum0), "+m"(sum1));
#endif
    const auto &activation = vectors[block];
    const auto &weights0 = matrix[block];
    const auto &weights1 = matrix[block + blocks];
    __m256i pairs0[4] = {
        _mm256_setzero_si256(), _mm256_setzero_si256(),
        _mm256_setzero_si256(), _mm256_setzero_si256()};
    __m256i pairs1[4] = {
        _mm256_setzero_si256(), _mm256_setzero_si256(),
        _mm256_setzero_si256(), _mm256_setzero_si256()};
    for (std::size_t group = 0; group < 8; ++group) {
      const auto w0 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(weights0.qs + group * 32));
      const auto w1 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(weights1.qs + group * 32));
#define EXPANDED_DOT4_ACCUMULATE(T)                                      \
      {                                                                  \
        const auto bv = broadcast4(activation.qs + (T) * 32 + group * 4); \
        pairs0[T] = _mm256_add_epi16(                                    \
            pairs0[T], _mm256_maddubs_epi16(w0, bv));                    \
        pairs1[T] = _mm256_add_epi16(                                    \
            pairs1[T], _mm256_maddubs_epi16(w1, bv));                    \
      }
      EXPANDED_DOT4_ACCUMULATE(0);
      EXPANDED_DOT4_ACCUMULATE(1);
      EXPANDED_DOT4_ACCUMULATE(2);
      EXPANDED_DOT4_ACCUMULATE(3);
#undef EXPANDED_DOT4_ACCUMULATE
#if defined(__GNUC__) || defined(__clang__)
      __asm__("" : "+x"(pairs0[0]), "+x"(pairs0[1]), "+x"(pairs0[2]), "+x"(pairs0[3]),
                   "+x"(pairs1[0]), "+x"(pairs1[1]), "+x"(pairs1[2]), "+x"(pairs1[3]));
#endif
    }
    const __m256 scales0 = _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(weights0.d)));
    const __m256 scales1 = _mm256_cvtph_ps(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(weights1.d)));
    for (std::size_t token = 0; token < 4; ++token) {
      const __m256i correction =
          _mm256_set1_epi32(8 * static_cast<int>(activation.sums[token]));
      const __m256 activation_scale = _mm256_set1_ps(activation.scales[token]);
      const __m256i dot0 = _mm256_sub_epi32(
          _mm256_madd_epi16(pairs0[token], ones), correction);
      const __m256i dot1 = _mm256_sub_epi32(
          _mm256_madd_epi16(pairs1[token], ones), correction);
      sum0[token] = _mm256_fmadd_ps(
          _mm256_cvtepi32_ps(dot0), _mm256_mul_ps(scales0, activation_scale),
          sum0[token]);
      sum1[token] = _mm256_fmadd_ps(
          _mm256_cvtepi32_ps(dot1), _mm256_mul_ps(scales1, activation_scale),
          sum1[token]);
    }
  }
  for (std::size_t token = 0; token < 4; ++token) {
    _mm256_storeu_ps(output + token * stride, sum0[token]);
    _mm256_storeu_ps(output + token * stride + 8, sum1[token]);
  }
}"""
text = text.replace(helper_anchor, helper_code + "\n" + helper_anchor, 1)
dispatch_code = r"""  // For long prefill, prepare each 16-row Q4 panel once per 32-token window.
  // Smaller workloads and all decode calls retain the original packed kernel.
  if constexpr (!NL) {
    if (blocks >= 64 && count >= 64 && rows >= 16) {
      constexpr std::size_t token_block = 32;
      std::vector<ExpandedQ4BlockX8> expanded(2 * blocks);
      for (std::size_t tb = 0; tb < count; tb += token_block) {
        const std::size_t tend =
            tb + token_block < count ? tb + token_block : count;
        std::size_t r = 0;
        for (; r + 2 <= rows / 8; r += 2) {
          for (std::size_t block = 0; block < blocks; ++block) {
            expand_q4_panel_block(matrix[r * blocks + block], expanded[block]);
            expand_q4_panel_block(
                matrix[(r + 1) * blocks + block], expanded[blocks + block]);
          }
          for (std::size_t token = tb; token + 4 <= tend; token += 4) {
            paired_tile_16x4_expanded(
                expanded.data(), vectors + (token / 4) * blocks,
                output + token * stride + r * 8, blocks, stride);
          }
        }
        // The executor can hand a worker an odd number of eight-row tiles.
        // Keep the final unpaired tile on the proven original path.
        for (; r < rows / 8; ++r) {
          for (std::size_t token = tb; token + 4 <= tend; token += 4) {
            tile<NL>(matrix + r * blocks, vectors + (token / 4) * blocks,
                     output + token * stride + r * 8, blocks, stride,
                     std::make_index_sequence<4>{});
          }
        }
      }
      return;
    }
  }"""
text = text.replace(dispatch_anchor, "#if DOT4_AVX2\n" + dispatch_code + dispatch_anchor[len("#if DOT4_AVX2\n"):], 1)

source.write_text(text, encoding="utf-8", newline="\n")
print("Native Q4 AVX2 prefill panel reuse patch applied.")
