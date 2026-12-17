#pragma once
/// adaptive-inference-router  –  Prometheus-compatible metrics
/// ─────────────────────────────────────────────────────────────

#include "router/types.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace air {

/// Thread-safe metrics collector that exposes an endpoint in
/// Prometheus text exposition format.
///
/// Metrics exported:
///   air_requests_total{tier}            counter
///   air_request_latency_seconds{tier}   histogram
///   air_cost_usd_total{tier}            counter
///   air_cost_saved_usd_total            counter
///   air_escalations_total               counter
///   air_classifier_latency_seconds      histogram
///   air_quality_score{tier}             summary
///   air_queue_depth{tier}               gauge
class MetricsExporter {
public:
    MetricsExporter();
    ~MetricsExporter() = default;

    /// Record a completed request.
    void record_request(Tier tier, double latency_ms, double cost_usd,
                        double quality_score = -1.0);

    /// Record a classifier invocation.
    void record_classification(double latency_us, int batch_size);

    /// Record an escalation event.
    void record_escalation(Tier from, Tier to);

    /// Record cost that *would* have been spent on the large tier.
    void record_hypothetical_cost(double cost_usd);

    /// Update queue depth gauge for a tier.
    void set_queue_depth(Tier tier, size_t depth);

    /// Render all metrics in Prometheus text format.
    std::string render_prometheus() const;

    /// Get a human-readable summary (for logging / dashboards).
    std::string render_summary() const;

    /// Reset all counters (for testing).
    void reset();

private:
    // histogram bucket boundaries (latency in ms)
    static constexpr double kLatencyBuckets[] = {
        1, 5, 10, 25, 50, 100, 250, 500, 1000, 5000, 10000
    };
    static constexpr int kNumLatencyBuckets = 11;

    struct TierMetrics {
        std::atomic<uint64_t> request_count{0};
        std::atomic<double>   total_latency_ms{0.0};
        std::atomic<double>   total_cost_usd{0.0};
        std::atomic<double>   total_quality{0.0};
        std::atomic<uint64_t> quality_count{0};
        std::atomic<size_t>   queue_depth{0};

        // latency histogram buckets
        std::atomic<uint64_t> latency_buckets[kNumLatencyBuckets] = {};
    };

    TierMetrics tier_metrics_[3];

    std::atomic<uint64_t> total_escalations_{0};
    std::atomic<double>   total_hypothetical_cost_{0.0};
    std::atomic<double>   total_classifier_latency_us_{0.0};
    std::atomic<uint64_t> total_classifications_{0};

    std::chrono::steady_clock::time_point start_time_;

    void append_counter(std::ostringstream& ss, const std::string& name,
                        const std::string& labels, double value) const;
    void append_gauge(std::ostringstream& ss, const std::string& name,
                      const std::string& labels, double value) const;
};

}  // namespace air
