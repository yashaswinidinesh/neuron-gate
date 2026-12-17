#pragma once
/// adaptive-inference-router  –  core routing engine
/// ──────────────────────────────────────────────────

#include "router/complexity_classifier.h"
#include "router/model_tier.h"
#include "router/types.h"

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace air {

class MetricsExporter;  // forward

/// The central router.  Accepts inference requests, scores them
/// with the CUDA complexity classifier, routes to the appropriate
/// model tier, and optionally escalates on low confidence.
///
///  ┌─────────┐     ┌──────────────┐     ┌──────────┐
///  │ Request  │────▶│  Classifier  │────▶│  Tier N  │
///  └─────────┘     │  (CUDA GPU)  │     └──────────┘
///                  └──────────────┘           │
///                        │  low confidence   ▼
///                        └────────────▶ Tier N+1
///                                      (escalate)
class InferenceRouter {
public:
    using ResponseCallback = std::function<void(InferenceResponse)>;

    struct Config {
        bool   enable_escalation    = true;
        float  escalation_threshold = 0.70f;  // confidence < this → escalate
        bool   enable_quality_check = false;   // run verifier on responses
        float  quality_threshold    = 0.5f;    // re-route if quality < this
        size_t max_pending_requests = 10000;
    };

    InferenceRouter(Config cfg,
                    std::unique_ptr<ComplexityClassifier> classifier,
                    std::shared_ptr<MetricsExporter> metrics = nullptr);
    ~InferenceRouter();

    /// Register a model tier.  Must register at least one before routing.
    void register_tier(std::unique_ptr<ModelTier> tier);

    /// Route a single request.  Response delivered via callback.
    void route(InferenceRequest req, ResponseCallback cb);

    /// Route a batch (more efficient — amortizes classifier kernel launch).
    void route_batch(std::vector<InferenceRequest> batch,
                     ResponseCallback cb);

    /// Snapshot of aggregate metrics.
    RouterMetrics metrics_snapshot() const;

    /// Total cost saved vs. routing everything to the largest tier.
    double cost_savings() const;

private:
    Config cfg_;
    std::unique_ptr<ComplexityClassifier> classifier_;
    std::shared_ptr<MetricsExporter>     metrics_;

    std::array<std::unique_ptr<ModelTier>, static_cast<size_t>(Tier::kCount)> tiers_;
    mutable std::mutex mu_;

    // live counters
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> escalations_{0};
    std::atomic<uint64_t> per_tier_count_[3] = {};
    std::atomic<double>   total_cost_{0.0};
    std::atomic<double>   hypothetical_large_cost_{0.0};

    // in-flight tracking for quality-based re-routing
    struct PendingEntry {
        InferenceRequest   req;
        ResponseCallback   cb;
        Tier               original_tier;
    };
    std::unordered_map<RequestId, PendingEntry> pending_;

    void dispatch(InferenceRequest& req, Tier tier, ResponseCallback cb);
    void on_response(InferenceResponse resp);
    Tier escalate(Tier current) const;
    ModelTier* find_tier(Tier t) const;
};

}  // namespace air
