/// adaptive-inference-router  –  unit tests (no test framework dependency)
/// ─────────────────────────────────────────────────────────────────────────

#include "router/complexity_classifier.h"
#include "router/inference_router.h"
#include "router/metrics_exporter.h"
#include "router/model_tier.h"
#include "router/request_batcher.h"
#include "router/types.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
#include <vector>

using namespace air;

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name)                                        \
    do {                                                  \
        std::cout << "  [TEST] " << #name << "... ";      \
        try {                                             \
            test_##name();                                \
            std::cout << "PASS\n";                        \
            tests_passed++;                               \
        } catch (const std::exception& e) {               \
            std::cout << "FAIL: " << e.what() << "\n";    \
            tests_failed++;                               \
        }                                                 \
    } while (0)

#define ASSERT_TRUE(cond)                                             \
    do { if (!(cond)) throw std::runtime_error(                       \
        std::string("Assertion failed: ") + #cond +                   \
        " at line " + std::to_string(__LINE__)); } while(0)

#define ASSERT_EQ(a, b)                                               \
    do { if ((a) != (b)) throw std::runtime_error(                    \
        std::string("Expected ") + std::to_string(b) +               \
        " but got " + std::to_string(a) +                             \
        " at line " + std::to_string(__LINE__)); } while(0)

// ── Test: tier_name utility ──────────────────────────────────
void test_tier_name() {
    ASSERT_TRUE(std::string(tier_name(Tier::kSmall))  == "small");
    ASSERT_TRUE(std::string(tier_name(Tier::kMedium)) == "medium");
    ASSERT_TRUE(std::string(tier_name(Tier::kLarge))  == "large");
}

// ── Test: score_to_tier mapping ──────────────────────────────
void test_score_to_tier() {
    ASSERT_EQ(cuda::score_to_tier(0.1f, 0.3f, 0.65f), 0);
    ASSERT_EQ(cuda::score_to_tier(0.3f, 0.3f, 0.65f), 0);
    ASSERT_EQ(cuda::score_to_tier(0.5f, 0.3f, 0.65f), 1);
    ASSERT_EQ(cuda::score_to_tier(0.65f, 0.3f, 0.65f), 1);
    ASSERT_EQ(cuda::score_to_tier(0.9f, 0.3f, 0.65f), 2);
}

// ── Test: MockTier processes requests ────────────────────────
void test_mock_tier() {
    TierConfig cfg;
    cfg.tier = Tier::kSmall;
    cfg.model_name = "test-small";
    cfg.cost_per_1k_tokens = 0.001f;
    cfg.max_batch_size = 4;
    cfg.max_seq_len = 512;
    cfg.gpu_device_id = 0;

    MockTier tier(cfg);

    std::atomic<bool> got_response{false};
    InferenceRequest req;
    req.id = 1;
    req.prompt = "Hello world";
    req.max_new_tokens = 32;

    tier.submit(std::move(req), [&](InferenceResponse resp) {
        ASSERT_EQ(resp.id, 1ULL);
        ASSERT_TRUE(resp.served_by == Tier::kSmall);
        ASSERT_TRUE(resp.tokens_generated > 0);
        ASSERT_TRUE(resp.estimated_cost_usd > 0.0f);
        got_response.store(true);
    });

    // wait with timeout
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!got_response.load()) {
        if (std::chrono::steady_clock::now() > deadline) {
            throw std::runtime_error("Timeout waiting for mock response");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// ── Test: RequestBatcher batches correctly ────────────────────
void test_request_batcher() {
    std::atomic<int> batch_count{0};
    std::atomic<int> total_items{0};

    RequestBatcher::Config cfg;
    cfg.max_batch_size = 4;
    cfg.max_wait = std::chrono::microseconds(1000);

    RequestBatcher batcher(cfg,
        [&](std::vector<InferenceRequest> batch) {
            batch_count.fetch_add(1);
            total_items.fetch_add(static_cast<int>(batch.size()));
            ASSERT_TRUE(batch.size() <= 4);
        });

    // enqueue 10 requests rapidly
    for (int i = 0; i < 10; ++i) {
        InferenceRequest req;
        req.id = static_cast<RequestId>(i);
        req.prompt = "test";
        batcher.enqueue(std::move(req));
    }

    batcher.shutdown();

    ASSERT_EQ(total_items.load(), 10);
    ASSERT_TRUE(batch_count.load() >= 3);  // at least 10/4 = 3 batches
}

// ── Test: MetricsExporter records correctly ───────────────────
void test_metrics_exporter() {
    MetricsExporter metrics;

    metrics.record_request(Tier::kSmall, 10.0, 0.001, 0.8);
    metrics.record_request(Tier::kSmall, 15.0, 0.002, 0.9);
    metrics.record_request(Tier::kLarge, 200.0, 0.05, 0.95);

    metrics.record_escalation(Tier::kSmall, Tier::kMedium);
    metrics.record_hypothetical_cost(0.15);

    auto prom = metrics.render_prometheus();
    ASSERT_TRUE(prom.find("air_requests_total") != std::string::npos);
    ASSERT_TRUE(prom.find("air_cost_usd_total") != std::string::npos);
    ASSERT_TRUE(prom.find("air_escalations_total") != std::string::npos);

    auto summary = metrics.render_summary();
    ASSERT_TRUE(summary.find("small tier: 2 requests") != std::string::npos);
    ASSERT_TRUE(summary.find("large tier: 1 requests") != std::string::npos);
}

// ── Test: InferenceRouter with forced tiers ──────────────────
void test_router_forced_tier() {
    ComplexityClassifier::Config cls_cfg;
    cls_cfg.gpu_device_id = 0;
    cls_cfg.max_batch_size = 4;
    cls_cfg.max_seq_len = 128;
    cls_cfg.vocab_size = 1000;

    auto classifier = std::make_unique<ComplexityClassifier>(cls_cfg);
    classifier->load_random_weights();

    InferenceRouter::Config router_cfg;
    router_cfg.enable_escalation = false;

    InferenceRouter router(router_cfg, std::move(classifier));

    // register only medium tier
    TierConfig medium;
    medium.tier = Tier::kMedium;
    medium.model_name = "test-medium";
    medium.cost_per_1k_tokens = 0.001f;
    medium.max_batch_size = 4;
    medium.max_seq_len = 512;
    medium.gpu_device_id = 0;
    router.register_tier(std::make_unique<MockTier>(medium));

    std::atomic<bool> done{false};

    InferenceRequest req;
    req.id = 42;
    req.prompt = "forced test";
    req.max_new_tokens = 16;
    req.force_tier = true;
    req.forced_tier = Tier::kMedium;

    router.route(std::move(req), [&](InferenceResponse resp) {
        ASSERT_EQ(resp.id, 42ULL);
        ASSERT_TRUE(resp.served_by == Tier::kMedium);
        done.store(true);
    });

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!done.load()) {
        if (std::chrono::steady_clock::now() > deadline) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_TRUE(done.load());
}

// ── Test: full pipeline with 3 tiers ─────────────────────────
void test_full_pipeline() {
    ComplexityClassifier::Config cls_cfg;
    cls_cfg.gpu_device_id = 0;
    cls_cfg.max_batch_size = 16;
    cls_cfg.max_seq_len = 256;
    cls_cfg.vocab_size = 32000;

    auto classifier = std::make_unique<ComplexityClassifier>(cls_cfg);
    classifier->load_random_weights();

    auto metrics = std::make_shared<MetricsExporter>();

    InferenceRouter::Config router_cfg;
    router_cfg.enable_escalation = true;
    router_cfg.escalation_threshold = 0.70f;

    InferenceRouter router(router_cfg, std::move(classifier), metrics);

    // register all 3 tiers
    for (int t = 0; t < 3; ++t) {
        TierConfig tc;
        tc.tier = static_cast<Tier>(t);
        tc.model_name = "test-" + std::string(tier_name(tc.tier));
        tc.cost_per_1k_tokens = 0.001f * (t + 1);
        tc.max_batch_size = 8;
        tc.max_seq_len = 512;
        tc.gpu_device_id = 0;
        router.register_tier(std::make_unique<MockTier>(tc));
    }

    int num_requests = 20;
    std::atomic<int> completed{0};

    for (int i = 0; i < num_requests; ++i) {
        InferenceRequest req;
        req.id = static_cast<RequestId>(i);
        req.prompt = "test request " + std::to_string(i);
        req.max_new_tokens = 32;

        // vary token IDs to get different complexity scores
        int len = 10 + i * 5;
        req.token_ids.resize(len);
        for (int j = 0; j < len; ++j) {
            req.token_ids[j] = (i * 7 + j * 13) % 32000;
        }

        router.route(std::move(req), [&](InferenceResponse) {
            completed.fetch_add(1);
        });
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (completed.load() < num_requests) {
        if (std::chrono::steady_clock::now() > deadline) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    ASSERT_EQ(completed.load(), num_requests);

    auto snap = router.metrics_snapshot();
    ASSERT_EQ(snap.total_requests, static_cast<uint64_t>(num_requests));

    // should have spread across tiers
    uint64_t total_tier = 0;
    for (int t = 0; t < 3; ++t) total_tier += snap.requests_per_tier[t];
    ASSERT_EQ(total_tier, static_cast<uint64_t>(num_requests));
}

// ═══════════════════════════════════════════════════════════════
// Runner
// ═══════════════════════════════════════════════════════════════

int main() {
    std::cout << "═══ Adaptive Inference Router — Unit Tests ═══\n\n";

    TEST(tier_name);
    TEST(score_to_tier);
    TEST(mock_tier);
    TEST(request_batcher);
    TEST(metrics_exporter);
    TEST(router_forced_tier);
    TEST(full_pipeline);

    std::cout << "\n═══ Results: " << tests_passed << " passed, "
              << tests_failed << " failed ═══\n";

    return tests_failed > 0 ? 1 : 0;
}
