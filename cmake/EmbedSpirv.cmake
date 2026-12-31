if(NOT DEFINED INPUT_FILE OR NOT DEFINED OUTPUT_FILE)
    message(FATAL_ERROR "INPUT_FILE and OUTPUT_FILE are required")
endif()

file(READ "${INPUT_FILE}" SPIRV_HEX HEX)
string(LENGTH "${SPIRV_HEX}" HEX_LENGTH)
math(EXPR REMAINDER "${HEX_LENGTH} % 8")
if(NOT REMAINDER EQUAL 0)
    message(FATAL_ERROR "SPIR-V byte size is not divisible by four")
endif()

set(WORDS "")
set(OFFSET 0)
while(OFFSET LESS HEX_LENGTH)
    string(SUBSTRING "${SPIRV_HEX}" ${OFFSET} 8 WORD_BYTES)
    string(SUBSTRING "${WORD_BYTES}" 0 2 BYTE0)
    string(SUBSTRING "${WORD_BYTES}" 2 2 BYTE1)
    string(SUBSTRING "${WORD_BYTES}" 4 2 BYTE2)
    string(SUBSTRING "${WORD_BYTES}" 6 2 BYTE3)
    # SPIR-V binaries are little-endian. Emit numeric host-endian uint32 words.
    string(APPEND WORDS "0x${BYTE3}${BYTE2}${BYTE1}${BYTE0}U,")
    math(EXPR OFFSET "${OFFSET} + 8")
endwhile()

file(WRITE "${OUTPUT_FILE}"
"#pragma once
#include <cstdint>
namespace inference::detail {
inline constexpr std::uint32_t kMatmulF32ShaderSpirv[] = { ${WORDS} };
}
")
