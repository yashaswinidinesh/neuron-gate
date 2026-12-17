/// adaptive-inference-router  –  demo / benchmark driver
/// ───────────────────────────────────────────────────────
/// Runs the full pipeline with MockTier backends to demonstrate
/// the routing logic and cost savings.  Replace MockTier with
/// TensorRTTier for production use.

#include "router/complexity_classifier.h"
#include "router/inference_router.h"
#include "router/metrics_exporter.h"
#include "router/model_tier.h"
#include "router/request_batcher.h"
#include "router/types.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace air;

// ═══════════════════════════════════════════════════════════════
// Synthetic workload generator
// ═══════════════════════════════════════════════════════════════

struct WorkloadConfig {
    int    num_requests    = 200;
    int    max_prompt_len  = 512;
    float  easy_fraction   = 0.5f;   // fraction of trivial queries
    float  medium_fraction = 0.3f;   // fraction of moderate queries
    // remaining fraction → hard queries
    unsigned seed = 12345;
};

std::vector<InferenceRequest> generate_workload(const WorkloadConfig& wc) {
    std::mt19937 rng(wc.seed);
    std::vector<InferenceRequest> requests;
    requests.reserve(wc.num_requests);

    for (int i = 0; i < wc.num_requests; ++i) {
        InferenceRequest req;
        req.id = static_cast<RequestId>(i + 1);

        // Decide complexity category
        float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
        int complexity;
        if (r < wc.easy_fraction) {
            complexity = 0;  // easy: short, common tokens
        } else if (r < wc.easy_fraction + wc.medium_fraction) {
            complexity = 1;  // medium
        } else {
            complexity = 2;  // hard: long, diverse tokens
        }

        // Generate token IDs with characteristics matching complexity
        int seq_len;
        int vocab_range;
        switch (complexity) {
            case 0:
                seq_len = std::uniform_int_distribution<>(10, 50)(rng);
                vocab_range = 1000;  // common tokens only
                break;
            case 1:
                seq_len = std::uniform_int_distribution<>(50, 200)(rng);
                vocab_range = 10000;
                break;
            default:
                seq_len = std::uniform_int_distribution<>(200, wc.max_prompt_len)(rng);
                vocab_range = 32000;  // full vocabulary
                break;
        }

        req.token_ids.resize(seq_len);
        for (int j = 0; j < seq_len; ++j) {
            req.token_ids[j] = std::uniform_int_distribution<>(0, vocab_range - 1)(rng);
        }

        // Build a synthetic prompt string
        std::string prompt;
        switch (complexity) {
            case 0: prompt = "What is 2+2?"; break;
            case 1: prompt = "Explain the differences between TCP and UDP protocols, "
                             "including their use cases and performance characteristics."; break;
            default: prompt = "Given the following complex multi-step scenario involving "
                              "distributed systems, real-time data processing, and machine "
                              "learning inference pipelines, analyze the trade-offs between "
                              "consistency, availability, and partition tolerance. Consider "
                              "the CAP theorem implications and propose an architecture that "
                              "minimizes latency while maintaining data integrity across "
                              "geographically distributed clusters with varying network "
                              "reliability. Include detailed failure mode analysis."; break;
        }
        req.prompt = prompt;
        req.max_new_tokens = static_cast<SeqLen>(64 + complexity * 64);

        requests.push_back(std::move(req));
    }

    return requests;
}

// ═══════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════

int main(int argc, char* argv[]) {
    std::cout << R"(
╔══════════════════════════════════════════════════════════════╗
║          Adaptive Inference Router — Demo Driver             ║
║  Cost-aware LLM routing with CUDA complexity classification  ║
╚══════════════════════════════════════════════════════════════╝
)" << std::endl;

    // ── Parse args ───────────────────────────────────────────
    int num_requests = 200;
    bool use_batcher = true;
    bool check_quality = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            num_requests = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-batch") == 0) {
            use_batcher = false;
        } else if (std::strcmp(argv[i], "--quality-check") == 0) {
            check_quality = true;
        } else if (std::strcmp(argv[i], "-h") == 0 ||
                   std::strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: air_server [-n NUM_REQUESTS] [--no-batch] [--quality-check]\n";
            return 0;
        }
    }

    // ── Classifier ───────────────────────────────────────────
    ComplexityClassifier::Config cls_cfg;
    cls_cfg.gpu_device_id  = 0;
    cls_cfg.max_batch_size = 64;
    cls_cfg.max_seq_len    = 512;
    cls_cfg.vocab_size     = 32000;
    cls_cfg.thresh_small   = 0.30f;
    cls_cfg.thresh_medium  = 0.65f;
    cls_cfg.min_confidence = 0.70f;

    auto classifier = std::make_unique<ComplexityClassifier>(cls_cfg);
    classifier->load_random_weights(42);  // demo mode

    std::cout << "[init] Classifier loaded (random weights, demo mode)\n";
    std::cout << "       Thresholds: small ≤ " << cls_cfg.thresh_small
              << ", medium ≤ " << cls_cfg.thresh_medium
              << ", confidence ≥ " << cls_cfg.min_confidence << "\n";

    // ── Metrics ──────────────────────────────────────────────
    auto metrics = std::make_shared<MetricsExporter>();

    // ── Router ───────────────────────────────────────────────
    InferenceRouter::Config router_cfg;
    router_cfg.enable_escalation    = true;
    router_cfg.escalation_threshold = 0.70f;
    router_cfg.enable_quality_check = check_quality;
    router_cfg.quality_threshold    = 0.5f;

    InferenceRouter router(router_cfg, std::move(classifier), metrics);

    // ── Register model tiers ─────────────────────────────────
    {
        TierConfig small;
        small.tier = Tier::kSmall;
        small.model_name = "Llama-3.2-3B-INT4";
        small.cost_per_1k_tokens = 0.0001f;  // $0.10 / 1M tokens
        small.max_batch_size = 64;
        small.max_seq_len = 2048;
        small.gpu_device_id = 0;
        router.register_tier(std::make_unique<MockTier>(small));

        TierConfig medium;
        medium.tier = Tier::kMedium;
        medium.model_name = "Llama-3.1-8B-INT8";
        medium.cost_per_1k_tokens = 0.0005f;  // $0.50 / 1M tokens
        medium.max_batch_size = 32;
        medium.max_seq_len = 4096;
        medium.gpu_device_id = 0;
        router.register_tier(std::make_unique<MockTier>(medium));

        TierConfig large;
        large.tier = Tier::kLarge;
        large.model_name = "Llama-3.1-70B-FP16";
        large.cost_per_1k_tokens = 0.003f;  // $3.00 / 1M tokens
        large.max_batch_size = 8;
        large.max_seq_len = 8192;
        large.gpu_device_id = 0;
        router.register_tier(std::make_unique<MockTier>(large));
    }

    std::cout << "[init] 3 model tiers registered (MockTier backends)\n";

    // ── Generate workload ────────────────────────────────────
    WorkloadConfig wc;
    wc.num_requests = num_requests;
    auto requests = generate_workload(wc);

    std::cout << "[workload] Generated " << requests.size()
              << " requests (50% easy, 30% medium, 20% hard)\n\n";

    // ── Run ──────────────────────────────────────────────────
    std::atomic<int> completed{0};
    std::mutex print_mu;
    auto start = std::chrono::steady_clock::now();

    auto on_response = [&](InferenceResponse resp) {
        int n = completed.fetch_add(1) + 1;
        if (n % 50 == 0 || n == num_requests) {
            std::lock_guard<std::mutex> lock(print_mu);
            std::cout << "[progress] " << n << "/" << num_requests
                      << " completed\n";
        }
    };

    if (use_batcher) {
        std::cout << "[mode] Batched routing (max_batch=32, max_wait=500μs)\n\n";

        RequestBatcher::Config batch_cfg;
        batch_cfg.max_batch_size = 32;
        batch_cfg.max_wait = std::chrono::microseconds(500);

        RequestBatcher batcher(batch_cfg,
            [&router, &on_response](std::vector<InferenceRequest> batch) {
                router.route_batch(std::move(batch), on_response);
            });

        for (auto& req : requests) {
            batcher.enqueue(std::move(req));
        }
        batcher.shutdown();
    } else {
        std::cout << "[mode] Single-request routing\n\n";

        for (auto& req : requests) {
            router.route(std::move(req), on_response);
        }
    }

    // wait for all responses
    while (completed.load() < num_requests) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    // ── Results ──────────────────────────────────────────────
    std::cout << "\n" << metrics->render_summary();
    std::cout << "\nWall-clock time: " << elapsed << "s\n";
    std::cout << "Throughput: " << num_requests / elapsed << " req/s\n";

    // ── Prometheus output ────────────────────────────────────
    std::cout << "\n── Prometheus metrics (pipe to file for scraping) ──\n";
    std::cout << metrics->render_prometheus();

    return 0;
}
