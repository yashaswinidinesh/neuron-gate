/// adaptive-inference-router  –  host-side classifier implementation
/// ─────────────────────────────────────────────────────────────────

#include "router/complexity_classifier.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace air {

// ═══════════════════════════════════════════════════════════════
// Construction / destruction
// ═══════════════════════════════════════════════════════════════

ComplexityClassifier::ComplexityClassifier(const Config& cfg)
    : cfg_(cfg)
{
    cudaSetDevice(cfg_.gpu_device_id);
    cudaStreamCreate(&stream_);
    allocate_buffers();
    d_weights_ = cuda::allocate_weights_on_device();

    if (!cfg_.weights_path.empty()) {
        load_weights(cfg_.weights_path);
    }
}

ComplexityClassifier::~ComplexityClassifier() {
    free_buffers();
    cuda::free_weights(d_weights_);
    if (stream_) cudaStreamDestroy(stream_);
}

ComplexityClassifier::ComplexityClassifier(ComplexityClassifier&& o) noexcept
    : cfg_(o.cfg_),
      d_weights_(o.d_weights_),
      weights_loaded_(o.weights_loaded_),
      d_token_ids_(o.d_token_ids_),
      d_seq_lens_(o.d_seq_lens_),
      d_features_(o.d_features_),
      d_scores_(o.d_scores_),
      d_confidence_(o.d_confidence_),
      stream_(o.stream_)
{
    o.d_token_ids_ = o.d_seq_lens_ = nullptr;
    o.d_features_ = o.d_scores_ = o.d_confidence_ = nullptr;
    o.d_weights_ = {};
    o.stream_ = nullptr;
}

ComplexityClassifier& ComplexityClassifier::operator=(ComplexityClassifier&& o) noexcept {
    if (this != &o) {
        free_buffers();
        cuda::free_weights(d_weights_);
        if (stream_) cudaStreamDestroy(stream_);

        cfg_ = o.cfg_;
        d_weights_ = o.d_weights_;
        weights_loaded_ = o.weights_loaded_;
        d_token_ids_ = o.d_token_ids_;
        d_seq_lens_ = o.d_seq_lens_;
        d_features_ = o.d_features_;
        d_scores_ = o.d_scores_;
        d_confidence_ = o.d_confidence_;
        stream_ = o.stream_;

        o.d_token_ids_ = o.d_seq_lens_ = nullptr;
        o.d_features_ = o.d_scores_ = o.d_confidence_ = nullptr;
        o.d_weights_ = {};
        o.stream_ = nullptr;
    }
    return *this;
}

// ═══════════════════════════════════════════════════════════════
// Buffer management
// ═══════════════════════════════════════════════════════════════

void ComplexityClassifier::allocate_buffers() {
    size_t B = cfg_.max_batch_size;
    size_t S = cfg_.max_seq_len;

    cudaMalloc(&d_token_ids_, B * S * sizeof(int32_t));
    cudaMalloc(&d_seq_lens_,  B * sizeof(int32_t));
    cudaMalloc(&d_features_,  B * cuda::kFeatureDim * sizeof(float));
    cudaMalloc(&d_scores_,    B * sizeof(float));
    cudaMalloc(&d_confidence_, B * sizeof(float));

    // zero-initialize token buffer (padding)
    cudaMemset(d_token_ids_, 0, B * S * sizeof(int32_t));
}

void ComplexityClassifier::free_buffers() {
    cudaFree(d_token_ids_);  d_token_ids_  = nullptr;
    cudaFree(d_seq_lens_);   d_seq_lens_   = nullptr;
    cudaFree(d_features_);   d_features_   = nullptr;
    cudaFree(d_scores_);     d_scores_     = nullptr;
    cudaFree(d_confidence_); d_confidence_ = nullptr;
}

// ═══════════════════════════════════════════════════════════════
// Weight loading
// ═══════════════════════════════════════════════════════════════

void ComplexityClassifier::load_random_weights(unsigned seed) {
    std::mt19937 rng(seed);
    // Xavier initialization
    auto xavier = [&](int fan_in, int fan_out) -> std::vector<float> {
        float limit = std::sqrt(6.0f / (fan_in + fan_out));
        std::uniform_real_distribution<float> dist(-limit, limit);
        std::vector<float> w(fan_in * fan_out);
        for (auto& v : w) v = dist(rng);
        return w;
    };

    auto zeros = [](int n) { return std::vector<float>(n, 0.0f); };

    auto fc1_w = xavier(cuda::kFeatureDim, 128);
    auto fc1_b = zeros(128);
    auto fc2_w = xavier(128, 64);
    auto fc2_b = zeros(64);
    auto fc3_w = xavier(64, 1);
    auto fc3_b = zeros(1);

    cuda::upload_weights(d_weights_,
        fc1_w.data(), fc1_b.data(),
        fc2_w.data(), fc2_b.data(),
        fc3_w.data(), fc3_b.data());

    weights_loaded_ = true;
}

void ComplexityClassifier::load_weights(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open weight file: " + path);
    }

    // Binary format: 6 tensors written sequentially as raw float arrays
    // with a 4-byte int32 size prefix each.
    auto read_tensor = [&](size_t expected) -> std::vector<float> {
        int32_t n;
        f.read(reinterpret_cast<char*>(&n), 4);
        if (static_cast<size_t>(n) != expected) {
            throw std::runtime_error("Weight size mismatch");
        }
        std::vector<float> data(n);
        f.read(reinterpret_cast<char*>(data.data()), n * sizeof(float));
        return data;
    };

    auto fc1_w = read_tensor(128 * 64);
    auto fc1_b = read_tensor(128);
    auto fc2_w = read_tensor(64 * 128);
    auto fc2_b = read_tensor(64);
    auto fc3_w = read_tensor(1 * 64);
    auto fc3_b = read_tensor(1);

    cuda::upload_weights(d_weights_,
        fc1_w.data(), fc1_b.data(),
        fc2_w.data(), fc2_b.data(),
        fc3_w.data(), fc3_b.data());

    weights_loaded_ = true;
}

// ═══════════════════════════════════════════════════════════════
// Scoring
// ═══════════════════════════════════════════════════════════════

ComplexityScore ComplexityClassifier::score(const InferenceRequest& req) {
    auto results = score_batch({req});
    return results[0];
}

std::vector<ComplexityScore> ComplexityClassifier::score_batch(
    const std::vector<InferenceRequest>& batch
) {
    if (!weights_loaded_) {
        throw std::runtime_error("Classifier weights not loaded");
    }
    if (batch.empty()) return {};

    std::lock_guard<std::mutex> lock(mu_);

    int B = static_cast<int>(
        std::min(batch.size(), static_cast<size_t>(cfg_.max_batch_size)));

    // ── Prepare host-side token data ─────────────────────────
    std::vector<int32_t> h_token_ids(B * cfg_.max_seq_len, 0);
    std::vector<int32_t> h_seq_lens(B, 0);

    for (int i = 0; i < B; ++i) {
        const auto& req = batch[i];
        int seq_len;

        if (!req.token_ids.empty()) {
            // use pre-tokenized IDs
            seq_len = static_cast<int>(
                std::min(req.token_ids.size(),
                         static_cast<size_t>(cfg_.max_seq_len)));
            std::memcpy(h_token_ids.data() + i * cfg_.max_seq_len,
                        req.token_ids.data(),
                        seq_len * sizeof(int32_t));
        } else {
            // fallback: use raw byte values as pseudo-tokens
            seq_len = static_cast<int>(
                std::min(req.prompt.size(),
                         static_cast<size_t>(cfg_.max_seq_len)));
            for (int j = 0; j < seq_len; ++j) {
                h_token_ids[i * cfg_.max_seq_len + j] =
                    static_cast<int32_t>(
                        static_cast<unsigned char>(req.prompt[j]));
            }
        }
        h_seq_lens[i] = seq_len;
    }

    // ── Upload to device ─────────────────────────────────────
    cudaMemcpyAsync(d_token_ids_, h_token_ids.data(),
                    B * cfg_.max_seq_len * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_seq_lens_, h_seq_lens.data(),
                    B * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);

    // ── Run extract + classify ───────────────────────────────
    cuda::launch_extract_and_classify(
        d_token_ids_, d_seq_lens_,
        d_scores_, d_confidence_,
        B, cfg_.max_seq_len, cfg_.vocab_size,
        d_weights_, stream_);

    // ── Download results ─────────────────────────────────────
    std::vector<float> h_scores(B);
    std::vector<float> h_confidence(B);

    cudaMemcpyAsync(h_scores.data(), d_scores_,
                    B * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_confidence.data(), d_confidence_,
                    B * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_);

    cudaStreamSynchronize(stream_);

    // ── Build results ────────────────────────────────────────
    std::vector<ComplexityScore> results(B);
    for (int i = 0; i < B; ++i) {
        results[i].raw_score  = h_scores[i];
        results[i].confidence = h_confidence[i];
        results[i].recommended_tier = apply_thresholds(
            h_scores[i], h_confidence[i]);
    }

    return results;
}

Tier ComplexityClassifier::apply_thresholds(
    float score, float confidence
) const {
    int tier_idx = cuda::score_to_tier(
        score, cfg_.thresh_small, cfg_.thresh_medium);

    // If confidence is low, escalate one tier as a safety margin
    if (confidence < cfg_.min_confidence &&
        tier_idx < static_cast<int>(Tier::kLarge)) {
        tier_idx++;
    }

    return static_cast<Tier>(tier_idx);
}

}  // namespace air
