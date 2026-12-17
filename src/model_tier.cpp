/// adaptive-inference-router  –  model tier implementations
/// ─────────────────────────────────────────────────────────

#include "router/model_tier.h"

#include <algorithm>
#include <chrono>
#include <random>
#include <sstream>
#include <thread>

namespace air {

// ═══════════════════════════════════════════════════════════════
// MockTier  –  returns synthetic text for testing / demo
// ═══════════════════════════════════════════════════════════════

MockTier::MockTier(TierConfig cfg) : cfg_(std::move(cfg)) {
    worker_ = std::thread([this] { worker_loop(); });
}

MockTier::~MockTier() {
    stop_.store(true);
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void MockTier::submit(InferenceRequest req, Callback cb) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        queue_.push_back({std::move(req), std::move(cb)});
    }
    cv_.notify_one();
}

size_t MockTier::queue_depth() const {
    std::lock_guard<std::mutex> lock(mu_);
    return queue_.size() + in_flight_.load(std::memory_order_relaxed);
}

bool MockTier::has_capacity() const {
    return queue_depth() < cfg_.max_batch_size * 2;
}

void MockTier::worker_loop() {
    while (!stop_.load()) {
        WorkItem item;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] {
                return !queue_.empty() || stop_.load();
            });
            if (stop_.load() && queue_.empty()) break;
            if (queue_.empty()) continue;
            item = std::move(queue_.front());
            queue_.pop_front();
        }

        in_flight_.fetch_add(1);
        auto resp = generate_mock(item.req);
        in_flight_.fetch_sub(1);
        item.cb(std::move(resp));
    }
}

InferenceResponse MockTier::generate_mock(const InferenceRequest& req) {
    // Simulate processing time proportional to tier capability
    // small → fast, large → slower but higher quality
    int base_ms;
    float quality_base;
    switch (cfg_.tier) {
        case Tier::kSmall:
            base_ms = 10;
            quality_base = 0.6f;
            break;
        case Tier::kMedium:
            base_ms = 50;
            quality_base = 0.8f;
            break;
        case Tier::kLarge:
            base_ms = 200;
            quality_base = 0.95f;
            break;
        default:
            base_ms = 100;
            quality_base = 0.7f;
    }

    // Add jitter proportional to sequence length
    int seq_factor = static_cast<int>(req.prompt.size()) / 100;
    int delay_ms = base_ms + seq_factor * 5;

    std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));

    // Build response
    InferenceResponse resp;
    resp.id = req.id;
    resp.served_by = cfg_.tier;
    resp.tokens_generated = std::min(req.max_new_tokens, (SeqLen)128);

    // Simulate cost based on tokens and tier pricing
    resp.gpu_seconds = delay_ms / 1000.0f;
    resp.estimated_cost_usd =
        cfg_.cost_per_1k_tokens * resp.tokens_generated / 1000.0f;

    // Generate mock text
    std::ostringstream oss;
    oss << "[" << cfg_.model_name << "] Response to request "
        << req.id << " (complexity-routed to " << tier_name(cfg_.tier)
        << " tier, " << resp.tokens_generated << " tokens, $"
        << resp.estimated_cost_usd << ")";
    resp.generated_text = oss.str();

    // Simulate quality score with some variance
    std::mt19937 rng(static_cast<unsigned>(req.id));
    std::normal_distribution<float> dist(quality_base, 0.05f);
    resp.quality_score = std::clamp(dist(rng), 0.0f, 1.0f);

    return resp;
}

}  // namespace air
