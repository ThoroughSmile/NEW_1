#pragma once

#include "inference/core/device.hpp"

#include <cstdint>
#include <string>

namespace inference {

struct CpuCapabilities {
    std::string vendor{"Unknown"};
    std::string architecture{"Unknown"};
    std::uint32_t logical_processors{1};

    FeatureSupport avx2{FeatureSupport::Unknown};
    FeatureSupport fma{FeatureSupport::Unknown};
    FeatureSupport f16c{FeatureSupport::Unknown};
    FeatureSupport avx512f{FeatureSupport::Unknown};
    FeatureSupport neon{FeatureSupport::Unknown};
    FeatureSupport sve{FeatureSupport::Unknown};
};

[[nodiscard]] CpuCapabilities detect_cpu_capabilities();

} // namespace inference
