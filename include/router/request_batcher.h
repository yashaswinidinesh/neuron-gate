#pragma once
/// adaptive-inference-router  –  micro-batching for classifier throughput
/// ──────────────────────────────────────────────────────────────────────

#include "router/types.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace air {

/// Accumulates incoming requests into micro-batches for the CUDA
/// classifier.  Flushes when either the batch is full or a timeout
/// expires, whichever comes first.
///
/// This amortizes kernel-launch overhead: launching the classifier
/// kernel for 1 request vs. 32 requests costs nearly the same in
/// wall-clock time, so batching = free throughput.
class RequestBatcher {
public:
    struct Config {
        size_t max_batch_size = 32;
        std::chrono::microseconds max_wait{500};  // 0.5 ms default
    };

    using Batch = std::vector<InferenceRequest>;
    using BatchCallback = std::function<void(Batch)>;

    /// The callback fires on the batcher's internal thread whenever
    /// a batch is ready.
    RequestBatcher(Config cfg, BatchCallback on_batch);
    ~RequestBatcher();

    /// Enqueue a single request (thread-safe).
    void enqueue(InferenceRequest req);

    /// Flush any partial batch immediately.
    void flush();

    /// Drain and stop.  Flushes remaining requests, then joins.
    void shutdown();

    size_t pending() const;

private:
    Config        cfg_;
    BatchCallback on_batch_;

    std::deque<InferenceRequest> queue_;
    mutable std::mutex           mu_;
    std::condition_variable      cv_;
    std::thread                  worker_;
    bool                         running_ = true;

    void worker_loop();
};

}  // namespace air
