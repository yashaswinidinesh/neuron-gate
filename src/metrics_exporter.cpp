/// adaptive-inference-router  –  Prometheus metrics exporter
/// ──────────────────────────────────────────────────────────

#include "router/metrics_exporter.h"

#include <chrono>
#include <iomanip>
#include <sstream>

namespace air {

MetricsExporter::MetricsExporter()
    : start_time_(std::chrono::steady_clock::now())
{}

void MetricsExporter::record_request(
    Tier tier, double latency_ms, double cost_usd, double quality_score
) {
    auto& m = tier_metrics_[static_cast<int>(tier)];
    m.request_count.fetch_add(1, std::memory_order_relaxed);

    // atomic double add via CAS loop
    {
        double prev = m.total_latency_ms.load(std::memory_order_relaxed);
        while (!m.total_latency_ms.compare_exchange_weak(
            prev, prev + latency_ms, std::memory_order_relaxed)) {}
    }
    {
        double prev = m.total_cost_usd.load(std::memory_order_relaxed);
        while (!m.total_cost_usd.compare_exchange_weak(
            prev, prev + cost_usd, std::memory_order_relaxed)) {}
    }

    if (quality_score >= 0.0) {
        double prev = m.total_quality.load(std::memory_order_relaxed);
        while (!m.total_quality.compare_exchange_weak(
            prev, prev + quality_score, std::memory_order_relaxed)) {}
        m.quality_count.fetch_add(1, std::memory_order_relaxed);
    }

    // histogram bucket
    for (int b = 0; b < kNumLatencyBuckets; ++b) {
        if (latency_ms <= kLatencyBuckets[b]) {
            m.latency_buckets[b].fetch_add(1, std::memory_order_relaxed);
            break;
        }
    }
}

void MetricsExporter::record_classification(double latency_us, int /*batch_size*/) {
    double prev = total_classifier_latency_us_.load(std::memory_order_relaxed);
    while (!total_classifier_latency_us_.compare_exchange_weak(
        prev, prev + latency_us, std::memory_order_relaxed)) {}
    total_classifications_.fetch_add(1, std::memory_order_relaxed);
}

void MetricsExporter::record_escalation(Tier /*from*/, Tier /*to*/) {
    total_escalations_.fetch_add(1, std::memory_order_relaxed);
}

void MetricsExporter::record_hypothetical_cost(double cost_usd) {
    double prev = total_hypothetical_cost_.load(std::memory_order_relaxed);
    while (!total_hypothetical_cost_.compare_exchange_weak(
        prev, prev + cost_usd, std::memory_order_relaxed)) {}
}

void MetricsExporter::set_queue_depth(Tier tier, size_t depth) {
    tier_metrics_[static_cast<int>(tier)].queue_depth.store(
        depth, std::memory_order_relaxed);
}

// ═══════════════════════════════════════════════════════════════
// Prometheus text exposition format
// ═══════════════════════════════════════════════════════════════

void MetricsExporter::append_counter(
    std::ostringstream& ss, const std::string& name,
    const std::string& labels, double value
) const {
    ss << name;
    if (!labels.empty()) ss << "{" << labels << "}";
    ss << " " << std::fixed << std::setprecision(6) << value << "\n";
}

void MetricsExporter::append_gauge(
    std::ostringstream& ss, const std::string& name,
    const std::string& labels, double value
) const {
    ss << name;
    if (!labels.empty()) ss << "{" << labels << "}";
    ss << " " << std::fixed << std::setprecision(2) << value << "\n";
}

std::string MetricsExporter::render_prometheus() const {
    std::ostringstream ss;

    ss << "# HELP air_requests_total Total inference requests per tier\n";
    ss << "# TYPE air_requests_total counter\n";
    for (int t = 0; t < 3; ++t) {
        std::string labels = "tier=\"" + std::string(tier_name(static_cast<Tier>(t))) + "\"";
        append_counter(ss, "air_requests_total", labels,
            static_cast<double>(tier_metrics_[t].request_count.load(std::memory_order_relaxed)));
    }

    ss << "# HELP air_cost_usd_total Total inference cost in USD per tier\n";
    ss << "# TYPE air_cost_usd_total counter\n";
    for (int t = 0; t < 3; ++t) {
        std::string labels = "tier=\"" + std::string(tier_name(static_cast<Tier>(t))) + "\"";
        append_counter(ss, "air_cost_usd_total", labels,
            tier_metrics_[t].total_cost_usd.load(std::memory_order_relaxed));
    }

    ss << "# HELP air_cost_saved_usd_total Cost saved vs always-large baseline\n";
    ss << "# TYPE air_cost_saved_usd_total counter\n";
    {
        double actual = 0, hypothetical = total_hypothetical_cost_.load(std::memory_order_relaxed);
        for (int t = 0; t < 3; ++t)
            actual += tier_metrics_[t].total_cost_usd.load(std::memory_order_relaxed);
        append_counter(ss, "air_cost_saved_usd_total", "", hypothetical - actual);
    }

    ss << "# HELP air_escalations_total Total routing escalations\n";
    ss << "# TYPE air_escalations_total counter\n";
    append_counter(ss, "air_escalations_total", "",
        static_cast<double>(total_escalations_.load(std::memory_order_relaxed)));

    ss << "# HELP air_queue_depth Current queue depth per tier\n";
    ss << "# TYPE air_queue_depth gauge\n";
    for (int t = 0; t < 3; ++t) {
        std::string labels = "tier=\"" + std::string(tier_name(static_cast<Tier>(t))) + "\"";
        append_gauge(ss, "air_queue_depth", labels,
            static_cast<double>(tier_metrics_[t].queue_depth.load(std::memory_order_relaxed)));
    }

    ss << "# HELP air_request_latency_seconds Request latency histogram\n";
    ss << "# TYPE air_request_latency_seconds histogram\n";
    for (int t = 0; t < 3; ++t) {
        std::string tl = "tier=\"" + std::string(tier_name(static_cast<Tier>(t))) + "\"";
        uint64_t cumulative = 0;
        for (int b = 0; b < kNumLatencyBuckets; ++b) {
            cumulative += tier_metrics_[t].latency_buckets[b].load(std::memory_order_relaxed);
            std::ostringstream labels;
            labels << tl << ",le=\"" << std::fixed << std::setprecision(3)
                   << (kLatencyBuckets[b] / 1000.0) << "\"";
            append_counter(ss, "air_request_latency_seconds_bucket",
                           labels.str(), static_cast<double>(cumulative));
        }
    }

    return ss.str();
}

std::string MetricsExporter::render_summary() const {
    std::ostringstream ss;

    auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start_time_).count();

    ss << "═══ Adaptive Inference Router — Metrics Summary ═══\n";
    ss << std::fixed << std::setprecision(2);
    ss << "Uptime: " << elapsed << "s\n\n";

    uint64_t total = 0;
    for (int t = 0; t < 3; ++t) {
        uint64_t count = tier_metrics_[t].request_count.load(std::memory_order_relaxed);
        double cost = tier_metrics_[t].total_cost_usd.load(std::memory_order_relaxed);
        double latency = tier_metrics_[t].total_latency_ms.load(std::memory_order_relaxed);
        double avg_lat = (count > 0) ? latency / count : 0.0;

        ss << "  " << tier_name(static_cast<Tier>(t)) << " tier: "
           << count << " requests, avg " << avg_lat << " ms, $" << cost << "\n";
        total += count;
    }

    double total_cost = 0;
    for (int t = 0; t < 3; ++t)
        total_cost += tier_metrics_[t].total_cost_usd.load(std::memory_order_relaxed);

    double hyp = total_hypothetical_cost_.load(std::memory_order_relaxed);
    double savings = hyp - total_cost;
    double pct = (hyp > 0) ? (savings / hyp * 100.0) : 0.0;

    ss << "\n  Total: " << total << " requests, $" << total_cost << " actual\n";
    ss << "  vs always-large: $" << hyp << " hypothetical\n";
    ss << "  Saved: $" << savings << " (" << pct << "%)\n";
    ss << "  Escalations: " << total_escalations_.load(std::memory_order_relaxed) << "\n";

    uint64_t cls = total_classifications_.load(std::memory_order_relaxed);
    if (cls > 0) {
        double avg_cls = total_classifier_latency_us_.load(std::memory_order_relaxed) / cls;
        ss << "  Avg classifier latency: " << avg_cls << " μs\n";
    }

    return ss.str();
}

void MetricsExporter::reset() {
    for (int t = 0; t < 3; ++t) {
        tier_metrics_[t].request_count.store(0);
        tier_metrics_[t].total_latency_ms.store(0.0);
        tier_metrics_[t].total_cost_usd.store(0.0);
        tier_metrics_[t].total_quality.store(0.0);
        tier_metrics_[t].quality_count.store(0);
        tier_metrics_[t].queue_depth.store(0);
        for (int b = 0; b < kNumLatencyBuckets; ++b)
            tier_metrics_[t].latency_buckets[b].store(0);
    }
    total_escalations_.store(0);
    total_hypothetical_cost_.store(0.0);
    total_classifier_latency_us_.store(0.0);
    total_classifications_.store(0);
    start_time_ = std::chrono::steady_clock::now();
}

}  // namespace air
