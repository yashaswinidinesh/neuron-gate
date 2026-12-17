#pragma once
/// adaptive-inference-router  –  CUDA classifier kernel interface
/// ───────────────────────────────────────────────────────────────
/// Runs a lightweight neural network on-GPU to classify query
/// complexity in <50 μs, enabling real-time routing decisions
/// without blocking the inference pipeline.

#include <cstdint>
#include <cuda_runtime.h>

namespace air { namespace cuda {

// ── Feature vector layout ────────────────────────────────────
// The classifier operates on a fixed-size feature vector extracted
// from the tokenized prompt.  Features are computed on-GPU to avoid
// host↔device round-trips.
//
// Feature indices:
//   [0]      sequence length (normalized)
//   [1]      unique token ratio
//   [2..33]  token-type histogram (32 bins: punctuation, digits,
//            rare-vocab, subword density, special tokens, …)
//   [34..49] bigram entropy features (16 bins)
//   [50..63] positional complexity (first/mid/last third stats)
//
static constexpr int kFeatureDim = 64;

// ── Classifier network layout ────────────────────────────────
// Two hidden layers with ReLU, final sigmoid output.
//   input(64) → fc1(64×128) → ReLU → fc2(128×64) → ReLU → fc3(64×1) → sigmoid
//
struct ClassifierWeights {
    float* fc1_weight;    // [128 × 64]  row-major
    float* fc1_bias;      // [128]
    float* fc2_weight;    // [64 × 128]
    float* fc2_bias;      // [64]
    float* fc3_weight;    // [1 × 64]
    float* fc3_bias;      // [1]
};

// ── Feature extraction ───────────────────────────────────────
// Extracts kFeatureDim features from a batch of token sequences.
//
// d_token_ids:  [batch_size × max_seq_len]  flattened token IDs (padded with 0)
// d_seq_lens:   [batch_size]                actual sequence lengths
// d_features:   [batch_size × kFeatureDim]  output feature matrix
//
void launch_extract_features(
    const int32_t* d_token_ids,
    const int32_t* d_seq_lens,
    float*         d_features,
    int            batch_size,
    int            max_seq_len,
    int            vocab_size,
    cudaStream_t   stream = nullptr
);

// ── Classifier forward pass ──────────────────────────────────
// Runs the 3-layer MLP on extracted features.
//
// d_features:   [batch_size × kFeatureDim]  input
// d_scores:     [batch_size]                output complexity scores [0,1]
// d_confidence: [batch_size]                classifier confidence [0,1]
//
void launch_classify(
    const float*             d_features,
    float*                   d_scores,
    float*                   d_confidence,
    int                      batch_size,
    const ClassifierWeights& weights,
    cudaStream_t             stream = nullptr
);

// ── Combined: extract + classify in one call ─────────────────
void launch_extract_and_classify(
    const int32_t*           d_token_ids,
    const int32_t*           d_seq_lens,
    float*                   d_scores,
    float*                   d_confidence,
    int                      batch_size,
    int                      max_seq_len,
    int                      vocab_size,
    const ClassifierWeights& weights,
    cudaStream_t             stream = nullptr
);

// ── Weight management ────────────────────────────────────────
// Allocate device memory and copy weights from host.
ClassifierWeights allocate_weights_on_device();
void upload_weights(ClassifierWeights& d_weights,
                    const float* h_fc1_w, const float* h_fc1_b,
                    const float* h_fc2_w, const float* h_fc2_b,
                    const float* h_fc3_w, const float* h_fc3_b);
void free_weights(ClassifierWeights& d_weights);

// ── Utility ──────────────────────────────────────────────────
// Map raw score → tier given thresholds [small_max, medium_max]
// Runs on host (latency is negligible for a single comparison).
inline int score_to_tier(float score, float thresh_small, float thresh_medium) {
    if (score <= thresh_small)  return 0;  // Tier::kSmall
    if (score <= thresh_medium) return 1;  // Tier::kMedium
    return 2;                              // Tier::kLarge
}

}}  // namespace air::cuda
