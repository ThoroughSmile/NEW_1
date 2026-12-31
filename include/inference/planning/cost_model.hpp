#pragma once

#include "inference/core/kernel_request.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace inference {

struct KernelMeasurement {
    KernelRequest request;
    std::string device_id;

    // Median and p90 execution time from repeated measurements, in microseconds.
    double median_execution_us{0.0};
    double p90_execution_us{0.0};

    // Measured dispatch overhead and transfer time for this workload.
    double launch_overhead_us{0.0};
    double input_transfer_us{0.0};
    double output_transfer_us{0.0};
    double synchronization_us{0.0};
    double merge_us{0.0};
};

struct LatencyEstimate {
    double execution_us{0.0};
    double p90_execution_us{0.0};
    double launch_us{0.0};
    double input_transfer_us{0.0};
    double output_transfer_us{0.0};
    double synchronization_us{0.0};
    double merge_us{0.0};
    double total_us{0.0};
    double p90_total_us{0.0};
};

class CostModel {
public:
    // Invalid measurements are rejected. An exact duplicate request/device pair
    // is replaced by the newer measurement.
    void record(KernelMeasurement measurement);

    // Exact shape matching only: unseen workloads receive no invented estimate.
    [[nodiscard]] std::optional<LatencyEstimate> estimate(
        const KernelRequest& request,
        const std::string& device_id,
        bool input_is_resident,
        bool output_stays_resident
    ) const;

    [[nodiscard]] std::size_t profile_count() const noexcept;

private:
    std::vector<KernelMeasurement> measurements_;
};

} // namespace inference
