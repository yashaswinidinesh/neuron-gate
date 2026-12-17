#pragma once
/// adaptive-inference-router  –  model tier abstraction
/// ─────────────────────────────────────────────────────

#include "router/types.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace air {

/// Abstract base for a model backend.  Each tier owns one or more
/// GPU devices and processes inference requests asynchronously.
///
/// Concrete implementations:
///   - TensorRTTier   (uses TensorRT-LLM C++ runtime)
///   - MockTier       (returns canned text; for testing / demo)
class ModelTier {
public:
    using Callback = std::function<void(InferenceResponse)>;

    virtual ~ModelTier() = default;

    /// Submit a request.  The callback fires on a worker thread
    /// once the response is ready.
    virtual void submit(InferenceRequest req, Callback cb) = 0;

    /// How many requests are queued / in-flight.
    virtual size_t queue_depth() const = 0;

    /// True if the tier can accept more work right now.
    virtual bool has_capacity() const = 0;

    /// Tier identity.
    virtual Tier tier() const = 0;
    virtual const TierConfig& config() const = 0;
};

// ── Mock tier (always available, no GPU required) ────────────
class MockTier : public ModelTier {
public:
    explicit MockTier(TierConfig cfg);
    ~MockTier() override;

    void   submit(InferenceRequest req, Callback cb) override;
    size_t queue_depth() const override;
    bool   has_capacity() const override;
    Tier   tier() const override { return cfg_.tier; }
    const TierConfig& config() const override { return cfg_; }

private:
    TierConfig cfg_;

    // simple thread-pool of 1 worker
    struct WorkItem {
        InferenceRequest req;
        Callback         cb;
    };

    std::deque<WorkItem>    queue_;
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::thread             worker_;
    std::atomic<bool>       stop_{false};
    std::atomic<size_t>     in_flight_{0};

    void worker_loop();
    InferenceResponse generate_mock(const InferenceRequest& req);
};

#ifdef AIR_HAS_TENSORRT
// ── TensorRT-LLM tier (real inference) ───────────────────────
class TensorRTTier : public ModelTier {
public:
    explicit TensorRTTier(TierConfig cfg);
    ~TensorRTTier() override;

    void   submit(InferenceRequest req, Callback cb) override;
    size_t queue_depth() const override;
    bool   has_capacity() const override;
    Tier   tier() const override { return cfg_.tier; }
    const TierConfig& config() const override { return cfg_; }

private:
    TierConfig cfg_;
    // TensorRT-LLM runtime handles would go here
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace air
