#include "inference/planning/cost_model.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace inference {
namespace {

bool finite_non_negative(double value) noexcept {
    return std::isfinite(value) && value >= 0.0;
}

} // namespace

void CostModel::record(KernelMeasurement measurement) {
    if (measurement.device_id.empty()
        || !std::isfinite(measurement.median_execution_us)
        || !std::isfinite(measurement.p90_execution_us)
        || measurement.median_execution_us <= 0.0
        || measurement.p90_execution_us < measurement.median_execution_us
        || !finite_non_negative(measurement.launch_overhead_us)
        || !finite_non_negative(measurement.input_transfer_us)
        || !finite_non_negative(measurement.output_transfer_us)
        || !finite_non_negative(measurement.synchronization_us)
        || !finite_non_negative(measurement.merge_us)) {
        throw std::invalid_argument("Kernel measurement contains an invalid device, latency, or overhead value.");
    }

    for (auto& existing : measurements_) {
        if (existing.request == measurement.request
            && existing.device_id == measurement.device_id) {
            existing = std::move(measurement);
            return;
        }
    }
    measurements_.push_back(std::move(measurement));
}

std::optional<LatencyEstimate> CostModel::estimate(
    const KernelRequest& request,
    const std::string& device_id,
    bool input_is_resident,
    bool output_stays_resident) const {
    for (const auto& measurement : measurements_) {
        if (!(measurement.request == request)
            || measurement.device_id != device_id) {
            continue;
        }

        LatencyEstimate result;
        result.execution_us = measurement.median_execution_us;
        result.p90_execution_us = measurement.p90_execution_us;
        result.launch_us = measurement.launch_overhead_us;
        result.input_transfer_us = input_is_resident ? 0.0 : measurement.input_transfer_us;
        result.output_transfer_us = output_stays_resident ? 0.0 : measurement.output_transfer_us;
        result.synchronization_us = measurement.synchronization_us;
        result.merge_us = measurement.merge_us;
        const double overhead = result.launch_us + result.input_transfer_us
            + result.output_transfer_us + result.synchronization_us + result.merge_us;
        result.total_us = result.execution_us + overhead;
        result.p90_total_us = result.p90_execution_us + overhead;
        return result;
    }
    return std::nullopt;
}

std::size_t CostModel::profile_count() const noexcept {
    return measurements_.size();
}

} // namespace inference
