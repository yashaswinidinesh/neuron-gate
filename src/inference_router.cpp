/// adaptive-inference-router  –  core routing engine
/// ──────────────────────────────────────────────────

#include "router/inference_router.h"
#include "router/metrics_exporter.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace air {

InferenceRouter::InferenceRouter(
    Config cfg,
    std::unique_ptr<ComplexityClassifier> classifier,
    std::shared_ptr<MetricsExporter> metrics
)
    : cfg_(cfg),
      classifier_(std::move(classifier)),
      metrics_(std::move(metrics))
{
    tiers_.fill(nullptr);
}

InferenceRouter::~InferenceRouter() = default;

void InferenceRouter::register_tier(std::unique_ptr<ModelTier> tier) {
    auto idx = static_cast<size_t>(tier->tier());
    if (idx >= tiers_.size()) {
        throw std::out_of_range("Invalid tier index");
    }
    std::lock_guard<std::mutex> lock(mu_);
    tiers_[idx] = std::move(tier);
}

// ═══════════════════════════════════════════════════════════════
// Single request routing
// ═══════════════════════════════════════════════════════════════

void InferenceRouter::route(InferenceRequest req, ResponseCallback cb) {
    req.arrival_time = std::chrono::steady_clock::now();

    // Handle forced-tier requests (bypass classifier)
    if (req.force_tier) {
        dispatch(req, req.forced_tier, std::move(cb));
        return;
    }

    // Score with the CUDA classifier
    auto score = classifier_->score(req);

    Tier target = score.recommended_tier;

    // Check if escalation is warranted
    if (cfg_.enable_escalation &&
        score.confidence < cfg_.escalation_threshold) {
        Tier escalated = escalate(target);
        if (escalated != target) {
            escalations_.fetch_add(1, std::memory_order_relaxed);
            target = escalated;
        }
    }

    dispatch(req, target, std::move(cb));
}

// ═══════════════════════════════════════════════════════════════
// Batch routing (amortizes classifier kernel launch)
// ═══════════════════════════════════════════════════════════════

void InferenceRouter::route_batch(
    std::vector<InferenceRequest> batch,
    ResponseCallback cb
) {
    auto now = std::chrono::steady_clock::now();
    for (auto& req : batch) {
        req.arrival_time = now;
    }

    // Separate forced-tier requests
    std::vector<InferenceRequest> needs_classification;
    for (auto& req : batch) {
        if (req.force_tier) {
            dispatch(req, req.forced_tier, cb);
        } else {
            needs_classification.push_back(std::move(req));
        }
    }

    if (needs_classification.empty()) return;

    // Batch classify
    auto scores = classifier_->score_batch(needs_classification);

    for (size_t i = 0; i < needs_classification.size(); ++i) {
        Tier target = scores[i].recommended_tier;

        if (cfg_.enable_escalation &&
            scores[i].confidence < cfg_.escalation_threshold) {
            Tier escalated = escalate(target);
            if (escalated != target) {
                escalations_.fetch_add(1, std::memory_order_relaxed);
                target = escalated;
            }
        }

        dispatch(needs_classification[i], target, cb);
    }
}

// ═══════════════════════════════════════════════════════════════
// Dispatch to a tier
// ═══════════════════════════════════════════════════════════════

void InferenceRouter::dispatch(
    InferenceRequest& req, Tier tier, ResponseCallback cb
) {
    auto* model = find_tier(tier);
    if (!model) {
        // Tier not registered — try escalating until we find one
        for (int t = static_cast<int>(tier) + 1;
             t < static_cast<int>(Tier::kCount); ++t) {
            model = find_tier(static_cast<Tier>(t));
            if (model) { tier = static_cast<Tier>(t); break; }
        }
        if (!model) {
            // Try de-escalating as last resort
            for (int t = static_cast<int>(tier) - 1; t >= 0; --t) {
                model = find_tier(static_cast<Tier>(t));
                if (model) { tier = static_cast<Tier>(t); break; }
            }
        }
        if (!model) {
            throw std::runtime_error("No model tier available");
        }
    }

    total_requests_.fetch_add(1, std::memory_order_relaxed);
    per_tier_count_[static_cast<int>(tier)].fetch_add(
        1, std::memory_order_relaxed);

    if (metrics_) {
        metrics_->set_queue_depth(tier, model->queue_depth());
    }

    // Track cost for the hypothetical "always use large" baseline
    auto* large = find_tier(Tier::kLarge);
    if (large) {
        float hyp_cost = large->config().cost_per_1k_tokens *
                         req.max_new_tokens / 1000.0f;
        double prev = hypothetical_large_cost_.load(std::memory_order_relaxed);
        while (!hypothetical_large_cost_.compare_exchange_weak(
            prev, prev + hyp_cost, std::memory_order_relaxed)) {}
    }

    // Store pending entry if quality checking is enabled
    if (cfg_.enable_quality_check) {
        std::lock_guard<std::mutex> lock(mu_);
        pending_[req.id] = {req, cb, tier};
    }

    auto arrival = req.arrival_time;
    RequestId rid = req.id;
    Tier served_tier = tier;

    model->submit(std::move(req),
        [this, cb, arrival, rid, served_tier](InferenceResponse resp) {
            resp.served_by = served_tier;

            // Compute latency
            auto now = std::chrono::steady_clock::now();
            double latency_ms = std::chrono::duration<double, std::milli>(
                now - arrival).count();

            // Update cost tracking
            double prev = total_cost_.load(std::memory_order_relaxed);
            while (!total_cost_.compare_exchange_weak(
                prev, prev + resp.estimated_cost_usd,
                std::memory_order_relaxed)) {}

            // Record metrics
            if (metrics_) {
                metrics_->record_request(served_tier, latency_ms,
                                         resp.estimated_cost_usd,
                                         resp.quality_score);
            }

            // Quality-based re-routing check
            if (cfg_.enable_quality_check &&
                resp.quality_score >= 0.0f &&
                resp.quality_score < cfg_.quality_threshold) {
                on_response(resp);
                return;
            }

            cb(std::move(resp));
        });
}

void InferenceRouter::on_response(InferenceResponse resp) {
    // Quality was too low — escalate and retry
    PendingEntry entry;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = pending_.find(resp.id);
        if (it == pending_.end()) return;
        entry = std::move(it->second);
        pending_.erase(it);
    }

    Tier next = escalate(entry.original_tier);
    if (next == entry.original_tier) {
        // Already at max tier — deliver what we have
        entry.cb(std::move(resp));
        return;
    }

    escalations_.fetch_add(1, std::memory_order_relaxed);
    dispatch(entry.req, next, entry.cb);
}

// ═══════════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════════

Tier InferenceRouter::escalate(Tier current) const {
    int next = static_cast<int>(current) + 1;
    if (next >= static_cast<int>(Tier::kCount)) {
        return current;  // already at highest
    }
    return static_cast<Tier>(next);
}

ModelTier* InferenceRouter::find_tier(Tier t) const {
    auto idx = static_cast<size_t>(t);
    if (idx >= tiers_.size()) return nullptr;
    return tiers_[idx].get();
}

RouterMetrics InferenceRouter::metrics_snapshot() const {
    RouterMetrics m;
    m.total_requests = total_requests_.load(std::memory_order_relaxed);
    for (int i = 0; i < 3; ++i) {
        m.requests_per_tier[i] = per_tier_count_[i].load(
            std::memory_order_relaxed);
    }
    m.total_cost_usd = total_cost_.load(std::memory_order_relaxed);
    m.cost_saved_vs_always_large =
        hypothetical_large_cost_.load(std::memory_order_relaxed) -
        m.total_cost_usd;
    m.escalations = escalations_.load(std::memory_order_relaxed);

    if (m.total_requests > 0) {
        m.avg_cost_per_request = m.total_cost_usd / m.total_requests;
    }

    return m;
}

double InferenceRouter::cost_savings() const {
    auto m = metrics_snapshot();
    return m.cost_saved_vs_always_large;
}

}  // namespace air
