/// adaptive-inference-router  –  micro-batch accumulator
/// ───────────────────────────────────────────────────────

#include "router/request_batcher.h"

namespace air {

RequestBatcher::RequestBatcher(Config cfg, BatchCallback on_batch)
    : cfg_(cfg), on_batch_(std::move(on_batch))
{
    worker_ = std::thread([this] { worker_loop(); });
}

RequestBatcher::~RequestBatcher() {
    shutdown();
}

void RequestBatcher::enqueue(InferenceRequest req) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        queue_.push_back(std::move(req));
    }
    cv_.notify_one();
}

void RequestBatcher::flush() {
    Batch batch;
    {
        std::lock_guard<std::mutex> lock(mu_);
        while (!queue_.empty()) {
            batch.push_back(std::move(queue_.front()));
            queue_.pop_front();
            if (batch.size() >= cfg_.max_batch_size) {
                on_batch_(std::move(batch));
                batch.clear();
            }
        }
    }
    if (!batch.empty()) {
        on_batch_(std::move(batch));
    }
}

void RequestBatcher::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        running_ = false;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();

    // flush remaining
    flush();
}

size_t RequestBatcher::pending() const {
    std::lock_guard<std::mutex> lock(mu_);
    return queue_.size();
}

void RequestBatcher::worker_loop() {
    while (true) {
        Batch batch;
        {
            std::unique_lock<std::mutex> lock(mu_);

            // wait until we have at least one item or should stop
            cv_.wait(lock, [this] {
                return !queue_.empty() || !running_;
            });

            if (!running_ && queue_.empty()) break;

            // try to fill up to max_batch_size within max_wait
            auto deadline = std::chrono::steady_clock::now() + cfg_.max_wait;

            while (batch.size() < cfg_.max_batch_size) {
                if (queue_.empty()) {
                    if (batch.empty()) {
                        // nothing at all yet, wait
                        cv_.wait_until(lock, deadline);
                    } else {
                        // have some items, wait briefly for more
                        auto status = cv_.wait_until(lock, deadline);
                        if (status == std::cv_status::timeout) break;
                    }
                    if (queue_.empty()) break;
                }

                batch.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
        }

        if (!batch.empty()) {
            on_batch_(std::move(batch));
        }
    }
}

}  // namespace air
