/// adaptive-inference-router  –  CUDA classifier kernels
/// ───────────────────────────────────────────────────────
/// Custom CUDA kernels for microsecond-latency query complexity
/// classification.  Designed to run entirely on-GPU so the routing
/// decision never stalls on a host↔device transfer.
///
/// Architecture:
///   1. Feature extraction — one thread-block per sequence
///   2. MLP forward pass — tiled matrix multiply + fused ReLU
///   3. Score + confidence output — single-pass reduction

#include "cuda/classifier_kernels.h"
#include <cstdio>
#include <cmath>
#include <curand_kernel.h>

namespace air { namespace cuda {

// ═══════════════════════════════════════════════════════════════
// Constants
// ═══════════════════════════════════════════════════════════════
static constexpr int kHistBins       = 32;
static constexpr int kBigramBins     = 16;
static constexpr int kPositionBins   = 14;
static constexpr int kFC1_OUT        = 128;
static constexpr int kFC2_OUT        = 64;
static constexpr int kWarpSize       = 32;

// ═══════════════════════════════════════════════════════════════
// Kernel 1: Feature extraction
// ═══════════════════════════════════════════════════════════════
//
// Each thread-block processes one sequence.  Threads within the
// block cooperatively compute:
//   - normalized sequence length           (1 feature)
//   - unique token ratio                   (1 feature)
//   - token-type histogram (32 bins)       (32 features)
//   - bigram entropy features (16 bins)    (16 features)
//   - positional complexity stats          (14 features)
//                                          ─────────────
//                                          64 features total

__device__ float safe_log2(float x) {
    return (x > 0.0f) ? log2f(x) : 0.0f;
}

__global__ void kernel_extract_features(
    const int32_t* __restrict__ token_ids,   // [B × max_seq_len]
    const int32_t* __restrict__ seq_lens,    // [B]
    float*         __restrict__ features,    // [B × 64]
    int max_seq_len,
    int vocab_size
) {
    const int bid = blockIdx.x;   // sequence index
    const int tid = threadIdx.x;
    const int seq_len = seq_lens[bid];
    const int32_t* seq = token_ids + bid * max_seq_len;
    float* out = features + bid * kFeatureDim;

    // shared memory for histograms
    __shared__ int s_hist[kHistBins];
    __shared__ int s_bigram_hist[kBigramBins];
    __shared__ int s_unique_count;
    __shared__ float s_position_accum[kPositionBins];

    // initialize shared memory
    if (tid < kHistBins)   s_hist[tid] = 0;
    if (tid < kBigramBins) s_bigram_hist[tid] = 0;
    if (tid < kPositionBins) s_position_accum[tid] = 0.0f;
    if (tid == 0) s_unique_count = 0;
    __syncthreads();

    // ── Pass 1: token-type histogram ─────────────────────────
    // Bin assignment heuristic (approximates tokenizer categories):
    //   bin 0:  special tokens (id < 10)
    //   bin 1:  punctuation range
    //   bin 2:  digits
    //   bin 3-6:  common vocabulary quartiles
    //   bin 7-30: rare vocabulary bins (logarithmic spacing)
    //   bin 31: out-of-vocab / very rare
    for (int i = tid; i < seq_len; i += blockDim.x) {
        int32_t tok = seq[i];
        int bin;
        if (tok < 10)                        bin = 0;
        else if (tok < 100)                  bin = 1;
        else if (tok < 200)                  bin = 2;
        else if (tok < vocab_size / 4)       bin = 3 + (tok % 4);
        else if (tok < vocab_size / 2)       bin = 7 + (tok % 12);
        else if (tok < vocab_size * 3 / 4)   bin = 19 + (tok % 6);
        else if (tok < vocab_size)           bin = 25 + (tok % 6);
        else                                  bin = 31;
        atomicAdd(&s_hist[bin], 1);
    }

    // ── Pass 2: bigram entropy ───────────────────────────────
    // Hash consecutive token pairs into bins, then compute
    // entropy over the distribution as a complexity signal.
    for (int i = tid; i < seq_len - 1; i += blockDim.x) {
        uint32_t h = (uint32_t)seq[i] * 2654435761u ^ (uint32_t)seq[i+1];
        int bin = h % kBigramBins;
        atomicAdd(&s_bigram_hist[bin], 1);
    }

    // ── Pass 3: positional complexity ────────────────────────
    // Split sequence into thirds; compute mean token magnitude
    // and variance proxy for each third, plus transitions between
    // thirds.
    int third = max(seq_len / 3, 1);
    for (int i = tid; i < seq_len; i += blockDim.x) {
        int region = min(i / third, 2);  // 0, 1, or 2
        float val = (float)seq[i] / (float)vocab_size;
        // mean accumulator (index 0-2 for each third)
        atomicAdd(&s_position_accum[region], val);
        // squared accumulator for variance (index 3-5)
        atomicAdd(&s_position_accum[region + 3], val * val);
        // count per region (index 6-8)
        atomicAdd(&s_position_accum[region + 6], 1.0f);
    }

    // ── Pass 4: approximate unique token count ───────────────
    // Use a simple hash-set approximation via warp-vote:
    // each thread checks if its token appeared earlier in the
    // sequence (linear scan within a small window).
    for (int i = tid; i < seq_len; i += blockDim.x) {
        bool is_unique = true;
        int window = min(i, 64);  // look back up to 64 tokens
        for (int j = i - window; j < i; ++j) {
            if (seq[j] == seq[i]) { is_unique = false; break; }
        }
        if (is_unique) atomicAdd(&s_unique_count, 1);
    }

    __syncthreads();

    // ── Write output features ────────────────────────────────
    if (tid == 0) {
        float seq_f = (float)seq_len;

        // [0] normalized sequence length
        out[0] = seq_f / (float)max_seq_len;

        // [1] unique token ratio
        out[1] = (float)s_unique_count / fmaxf(seq_f, 1.0f);

        // [2..33] normalized token-type histogram
        for (int b = 0; b < kHistBins; ++b) {
            out[2 + b] = (float)s_hist[b] / fmaxf(seq_f, 1.0f);
        }

        // [34..49] bigram entropy features
        int total_bigrams = max(seq_len - 1, 1);
        float entropy = 0.0f;
        for (int b = 0; b < kBigramBins; ++b) {
            float p = (float)s_bigram_hist[b] / (float)total_bigrams;
            out[34 + b] = p;
            entropy -= p * safe_log2(p);
        }
        // normalize entropy features by max possible entropy
        float max_entropy = safe_log2((float)kBigramBins);
        if (max_entropy > 0.0f) {
            for (int b = 0; b < kBigramBins; ++b) {
                out[34 + b] *= entropy / max_entropy;
            }
        }

        // [50..63] positional complexity
        for (int r = 0; r < 3; ++r) {
            float count = fmaxf(s_position_accum[r + 6], 1.0f);
            float mean = s_position_accum[r] / count;
            float var  = s_position_accum[r + 3] / count - mean * mean;
            out[50 + r * 2]     = mean;
            out[50 + r * 2 + 1] = sqrtf(fmaxf(var, 0.0f));
        }

        // transition features between regions
        for (int r = 0; r < 2; ++r) {
            float count_a = fmaxf(s_position_accum[r + 6], 1.0f);
            float count_b = fmaxf(s_position_accum[r + 7], 1.0f);
            float mean_a = s_position_accum[r] / count_a;
            float mean_b = s_position_accum[r + 1] / count_b;
            out[56 + r] = fabsf(mean_b - mean_a);
        }

        // remaining features: entropy summary stats
        out[58] = entropy;
        out[59] = entropy / max_entropy;  // normalized entropy
        out[60] = (float)s_unique_count;  // raw unique count
        out[61] = (seq_f > 100.0f) ? 1.0f : 0.0f;  // is_long flag
        out[62] = (float)s_hist[0] / fmaxf(seq_f, 1.0f);  // special token density
        out[63] = (float)s_hist[31] / fmaxf(seq_f, 1.0f); // rare token density
    }
}

// ═══════════════════════════════════════════════════════════════
// Kernel 2: MLP forward pass (fused matmul + bias + ReLU)
// ═══════════════════════════════════════════════════════════════
//
// For small matrices (batch ≤ 64, hidden ≤ 128), a custom tiled
// kernel outperforms cuBLAS due to lower launch overhead.
//
// Layout: row-major weights, features are [batch × in_dim].

template <int TILE_M, int TILE_N, int TILE_K, bool USE_RELU>
__global__ void kernel_gemm_bias_act(
    const float* __restrict__ A,       // [M × K]  input
    const float* __restrict__ W,       // [N × K]  weight (row-major, N = out_dim)
    const float* __restrict__ bias,    // [N]
    float*       __restrict__ C,       // [M × N]  output
    int M, int N, int K
) {
    __shared__ float sA[TILE_M][TILE_K];
    __shared__ float sW[TILE_N][TILE_K];

    int row = blockIdx.y * TILE_M + threadIdx.y;
    int col = blockIdx.x * TILE_N + threadIdx.x;

    float acc = 0.0f;

    for (int t = 0; t < (K + TILE_K - 1) / TILE_K; ++t) {
        int ak = t * TILE_K + threadIdx.x;
        int wk = t * TILE_K + threadIdx.y;

        sA[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
        sW[threadIdx.x][threadIdx.y] = (col < N && wk < K) ? W[col * K + wk] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_K; ++k) {
            acc += sA[threadIdx.y][k] * sW[threadIdx.x][k];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        acc += bias[col];
        if constexpr (USE_RELU) {
            acc = fmaxf(acc, 0.0f);
        }
        C[row * N + col] = acc;
    }
}

// ═══════════════════════════════════════════════════════════════
// Kernel 3: Sigmoid + confidence estimation
// ═══════════════════════════════════════════════════════════════
//
// The confidence score is derived from the sigmoid output's
// distance from 0.5 — a score near 0.5 means the classifier
// is uncertain.  We also factor in the hidden-layer activation
// magnitude as a secondary confidence signal.

__global__ void kernel_sigmoid_confidence(
    const float* __restrict__ logits,       // [B × 1]
    const float* __restrict__ hidden_norms, // [B]  L2 norm of last hidden layer
    float*       __restrict__ scores,       // [B]
    float*       __restrict__ confidence,   // [B]
    int B
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;

    float logit = logits[i];
    float sig = 1.0f / (1.0f + expf(-logit));
    scores[i] = sig;

    // confidence: how far from 0.5 the prediction is (0 → uncertain, 1 → certain)
    float decisiveness = 2.0f * fabsf(sig - 0.5f);

    // scale by hidden activation magnitude (clamped)
    float norm_factor = fminf(hidden_norms[i] / 10.0f, 1.0f);

    confidence[i] = decisiveness * 0.7f + norm_factor * 0.3f;
}

// Helper: compute L2 norm of each row
__global__ void kernel_row_l2_norm(
    const float* __restrict__ mat,  // [B × D]
    float*       __restrict__ norms, // [B]
    int B, int D
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B) return;

    float sum_sq = 0.0f;
    for (int j = 0; j < D; ++j) {
        float v = mat[row * D + j];
        sum_sq += v * v;
    }
    norms[row] = sqrtf(sum_sq);
}

// ═══════════════════════════════════════════════════════════════
// Host-callable launch functions
// ═══════════════════════════════════════════════════════════════

void launch_extract_features(
    const int32_t* d_token_ids,
    const int32_t* d_seq_lens,
    float*         d_features,
    int            batch_size,
    int            max_seq_len,
    int            vocab_size,
    cudaStream_t   stream
) {
    // one block per sequence, 256 threads per block
    dim3 grid(batch_size);
    dim3 block(256);
    kernel_extract_features<<<grid, block, 0, stream>>>(
        d_token_ids, d_seq_lens, d_features, max_seq_len, vocab_size);
}

void launch_classify(
    const float*             d_features,
    float*                   d_scores,
    float*                   d_confidence,
    int                      batch_size,
    const ClassifierWeights& w,
    cudaStream_t             stream
) {
    // allocate intermediate buffers
    float *d_hidden1, *d_hidden2, *d_logits, *d_norms;
    cudaMalloc(&d_hidden1, batch_size * kFC1_OUT * sizeof(float));
    cudaMalloc(&d_hidden2, batch_size * kFC2_OUT * sizeof(float));
    cudaMalloc(&d_logits,  batch_size * sizeof(float));
    cudaMalloc(&d_norms,   batch_size * sizeof(float));

    constexpr int TILE = 16;

    // Layer 1: features(B×64) × fc1_weight^T(64×128) + bias → ReLU
    {
        dim3 grid((kFC1_OUT + TILE - 1) / TILE, (batch_size + TILE - 1) / TILE);
        dim3 block(TILE, TILE);
        kernel_gemm_bias_act<TILE, TILE, TILE, true><<<grid, block, 0, stream>>>(
            d_features, w.fc1_weight, w.fc1_bias, d_hidden1,
            batch_size, kFC1_OUT, kFeatureDim);
    }

    // Layer 2: hidden1(B×128) × fc2_weight^T(128×64) + bias → ReLU
    {
        dim3 grid((kFC2_OUT + TILE - 1) / TILE, (batch_size + TILE - 1) / TILE);
        dim3 block(TILE, TILE);
        kernel_gemm_bias_act<TILE, TILE, TILE, true><<<grid, block, 0, stream>>>(
            d_hidden1, w.fc2_weight, w.fc2_bias, d_hidden2,
            batch_size, kFC2_OUT, kFC1_OUT);
    }

    // Compute L2 norm of hidden2 for confidence estimation
    {
        int threads = 256;
        int blocks = (batch_size + threads - 1) / threads;
        kernel_row_l2_norm<<<blocks, threads, 0, stream>>>(
            d_hidden2, d_norms, batch_size, kFC2_OUT);
    }

    // Layer 3: hidden2(B×64) × fc3_weight^T(64×1) + bias → logits
    {
        dim3 grid(1, (batch_size + TILE - 1) / TILE);
        dim3 block(TILE, TILE);
        kernel_gemm_bias_act<TILE, 1, TILE, false><<<grid, block, 0, stream>>>(
            d_hidden2, w.fc3_weight, w.fc3_bias, d_logits,
            batch_size, 1, kFC2_OUT);
    }

    // Sigmoid + confidence
    {
        int threads = 256;
        int blocks = (batch_size + threads - 1) / threads;
        kernel_sigmoid_confidence<<<blocks, threads, 0, stream>>>(
            d_logits, d_norms, d_scores, d_confidence, batch_size);
    }

    cudaFree(d_hidden1);
    cudaFree(d_hidden2);
    cudaFree(d_logits);
    cudaFree(d_norms);
}

void launch_extract_and_classify(
    const int32_t*           d_token_ids,
    const int32_t*           d_seq_lens,
    float*                   d_scores,
    float*                   d_confidence,
    int                      batch_size,
    int                      max_seq_len,
    int                      vocab_size,
    const ClassifierWeights& weights,
    cudaStream_t             stream
) {
    // allocate feature buffer
    float* d_features;
    cudaMalloc(&d_features, batch_size * kFeatureDim * sizeof(float));

    launch_extract_features(d_token_ids, d_seq_lens, d_features,
                            batch_size, max_seq_len, vocab_size, stream);

    launch_classify(d_features, d_scores, d_confidence,
                    batch_size, weights, stream);

    cudaFree(d_features);
}

// ═══════════════════════════════════════════════════════════════
// Weight management
// ═══════════════════════════════════════════════════════════════

ClassifierWeights allocate_weights_on_device() {
    ClassifierWeights w{};
    cudaMalloc(&w.fc1_weight, kFC1_OUT * kFeatureDim * sizeof(float));
    cudaMalloc(&w.fc1_bias,   kFC1_OUT * sizeof(float));
    cudaMalloc(&w.fc2_weight, kFC2_OUT * kFC1_OUT * sizeof(float));
    cudaMalloc(&w.fc2_bias,   kFC2_OUT * sizeof(float));
    cudaMalloc(&w.fc3_weight, 1 * kFC2_OUT * sizeof(float));
    cudaMalloc(&w.fc3_bias,   1 * sizeof(float));
    return w;
}

void upload_weights(ClassifierWeights& d_w,
                    const float* h_fc1_w, const float* h_fc1_b,
                    const float* h_fc2_w, const float* h_fc2_b,
                    const float* h_fc3_w, const float* h_fc3_b
) {
    cudaMemcpy(d_w.fc1_weight, h_fc1_w, kFC1_OUT * kFeatureDim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w.fc1_bias,   h_fc1_b, kFC1_OUT * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w.fc2_weight, h_fc2_w, kFC2_OUT * kFC1_OUT * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w.fc2_bias,   h_fc2_b, kFC2_OUT * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w.fc3_weight, h_fc3_w, 1 * kFC2_OUT * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w.fc3_bias,   h_fc3_b, 1 * sizeof(float), cudaMemcpyHostToDevice);
}

void free_weights(ClassifierWeights& w) {
    cudaFree(w.fc1_weight);  w.fc1_weight = nullptr;
    cudaFree(w.fc1_bias);    w.fc1_bias   = nullptr;
    cudaFree(w.fc2_weight);  w.fc2_weight = nullptr;
    cudaFree(w.fc2_bias);    w.fc2_bias   = nullptr;
    cudaFree(w.fc3_weight);  w.fc3_weight = nullptr;
    cudaFree(w.fc3_bias);    w.fc3_bias   = nullptr;
}

}}  // namespace air::cuda
