#pragma once
/// adaptive-inference-router  –  core type definitions
/// ─────────────────────────────────────────────────────

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace air {

// ── Token / sequence identifiers ─────────────────────
using TokenId   = int32_t;
using SeqLen    = uint32_t;
using RequestId = uint64_t;

// ── Model tier (ordered cheapest → most capable) ─────
enum class Tier : uint8_t {
    kSmall  = 0,   // e.g. INT4 Llama-3.2-3B
    kMedium = 1,   // e.g. INT8 Llama-3.1-8B
    kLarge  = 2,   // e.g. FP16 Llama-3.1-70B
    kCount  = 3
};

inline const char* tier_name(Tier t) {
    switch (t) {
        case Tier::kSmall:  return "small";
        case Tier::kMedium: return "medium";
        case Tier::kLarge:  return "large";
        default:            return "unknown";
    }
}

// ── Complexity signal produced by the CUDA classifier ─
struct ComplexityScore {
    float  raw_score;         // 0.0 → trivial, 1.0 → very complex
    float  confidence;        // classifier self-confidence [0,1]
    Tier   recommended_tier;  // tier the score maps to
};

// ── Inbound inference request ────────────────────────
struct InferenceRequest {
    RequestId              id;
    std::string            prompt;
    std::vector<TokenId>   token_ids;    // pre-tokenized (optional)
    SeqLen                 max_new_tokens = 256;

    // routing metadata
    bool                   force_tier = false;
    Tier                   forced_tier = Tier::kSmall;

    // timing
    std::chrono::steady_clock::time_point arrival_time;
};

// ── Response from a model tier ───────────────────────
struct InferenceResponse {
    RequestId   id;
    Tier        served_by;
    std::string generated_text;
    SeqLen      tokens_generated;

    // cost accounting
    float       gpu_seconds;
    float       estimated_cost_usd;

    // quality signal (from optional verifier)
    float       quality_score = -1.0f;   // -1 → not evaluated
};

// ── Per-tier configuration ───────────────────────────
struct TierConfig {
    Tier        tier;
    std::string model_path;        // path to TensorRT engine or GGUF
    std::string model_name;        // human-readable
    float       cost_per_1k_tokens;
    uint32_t    max_batch_size;
    uint32_t    max_seq_len;
    int         gpu_device_id;     // which GPU this tier lives on
};

// ── Router-level metrics snapshot ────────────────────
struct RouterMetrics {
    uint64_t total_requests           = 0;
    uint64_t requests_per_tier[3]     = {};
    double   avg_latency_ms           = 0.0;
    double   avg_cost_per_request     = 0.0;
    double   total_cost_usd           = 0.0;
    double   cost_saved_vs_always_large = 0.0;
    double   avg_quality_score        = 0.0;
    uint64_t escalations              = 0;  // routed up after low confidence
};

}  // namespace air
