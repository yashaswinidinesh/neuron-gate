#pragma once
/// adaptive-inference-router  –  host-side classifier wrapper
/// ─────────────────────────────────────────────────────────────

#include "router/types.h"
#include "cuda/classifier_kernels.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace air {

/// Wraps the CUDA classifier kernels with device-memory management,
/// weight loading, and batched scoring.  Thread-safe (serialized on
/// a mutex around the CUDA stream).
class ComplexityClassifier {
public:
    struct Config {
        int   gpu_device_id    = 0;
        int   max_batch_size   = 64;
        int   max_seq_len      = 2048;
        int   vocab_size       = 32000;

        // tier routing thresholds (applied to raw score)
        float thresh_small     = 0.30f;   // score ≤ 0.30 → small
        float thresh_medium    = 0.65f;   // score ≤ 0.65 → medium

        // minimum confidence to trust the classifier;
        // below this, escalate one tier as a safety margin
        float min_confidence   = 0.70f;

        std::string weights_path;  // path to binary weight file
    };

    explicit ComplexityClassifier(const Config& cfg);
    ~ComplexityClassifier();

    // non-copyable, movable
    ComplexityClassifier(const ComplexityClassifier&) = delete;
    ComplexityClassifier& operator=(const ComplexityClassifier&) = delete;
    ComplexityClassifier(ComplexityClassifier&&) noexcept;
    ComplexityClassifier& operator=(ComplexityClassifier&&) noexcept;

    /// Score a single request (convenience wrapper around batch).
    ComplexityScore score(const InferenceRequest& req);

    /// Score a batch of requests.  Returns one ComplexityScore per request.
    std::vector<ComplexityScore> score_batch(
        const std::vector<InferenceRequest>& batch);

    /// Generate random weights for benchmarking / demo mode.
    void load_random_weights(unsigned seed = 42);

    /// Load trained weights from a binary file.
    void load_weights(const std::string& path);

    const Config& config() const { return cfg_; }

private:
    Config                cfg_;
    cuda::ClassifierWeights d_weights_{};
    bool                  weights_loaded_ = false;

    // device buffers (pre-allocated for max_batch_size)
    int32_t* d_token_ids_   = nullptr;
    int32_t* d_seq_lens_    = nullptr;
    float*   d_features_    = nullptr;
    float*   d_scores_      = nullptr;
    float*   d_confidence_  = nullptr;

    cudaStream_t stream_    = nullptr;
    std::mutex   mu_;

    void allocate_buffers();
    void free_buffers();
    Tier apply_thresholds(float score, float confidence) const;
};

}  // namespace air
