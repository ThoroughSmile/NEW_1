#include <iostream>
#include <string>
#include <string_view>

namespace {
constexpr std::string_view kBase64 =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string encode_base64(std::string_view input) {
    std::string output;
    output.reserve(((input.size() + 2U) / 3U) * 4U);
    unsigned accumulator = 0;
    unsigned bits = 0;
    for (const unsigned char byte : input) {
        accumulator = (accumulator << 8U) | byte;
        bits += 8U;
        while (bits >= 6U) {
            bits -= 6U;
            output.push_back(kBase64[(accumulator >> bits) & 0x3fU]);
        }
    }
    if (bits != 0U) output.push_back(kBase64[(accumulator << (6U - bits)) & 0x3fU]);
    while ((output.size() % 4U) != 0U) output.push_back('=');
    return output;
}
} // namespace

int main() {
    // The Windows CRT writes READY with CRLF; the real bridge must accept it.
    std::cout << "READY\n" << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line.rfind("BEGIN\t", 0) != 0) {
            std::cout << "ERROR\t" << encode_base64("Expected BEGIN record.") << '\n' << std::flush;
            continue;
        }
        bool ended = false;
        while (std::getline(std::cin, line)) {
            if (line == "END") {
                ended = true;
                break;
            }
        }
        if (!ended) break;
        std::cout << "PREFILL_DONE\n" << std::flush;
        std::cout << "CHUNK\t" << encode_base64("Packaged runtime smoke test") << '\n';
        std::cout << "DONE\tstop\t5\t7\t12.5\t20.5\n" << std::flush;
    }
    return 0;
}
