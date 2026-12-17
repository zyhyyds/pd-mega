// v4_compressor_decode.hip — gfx936 fused single-window compressor decode step.
//
// Covers the compressed-window aggregation of HCA / CSA / Indexer compressors
// for one complete window at T=1 decode:
//   1) per-feature softmax over slots (HCA: rank slots; CSA/Indexer: 2*rank
//      slots, first rank from the previous window's Ca overlap when available)
//   2) weighted sum of bf16 KV
//   3) weighted RMSNorm over head_dim
//   4) partial interleaved RoPE on the trailing 64 dims (32 cos/sin pairs)
// Output is one bf16 compressed entry [1, 1, head_dim].

#include <hip/hip_runtime.h>
#include <stdint.h>

constexpr int COMP_ROPE_DIM = 64;
constexpr int COMP_ROPE_PAIRS = COMP_ROPE_DIM / 2;  // 32
constexpr int COMP_BLOCK_SIZE = 256;
constexpr int COMP_MAX_WAVES = COMP_BLOCK_SIZE / 64;

__device__ __forceinline__ float comp_bf2f(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t comp_f2bf(float value) {
    uint32_t u;
    __builtin_memcpy(&u, &value, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(u);
}

__device__ __forceinline__ float comp_round_bf(float value) {
    return comp_bf2f(comp_f2bf(value));
}

__device__ __forceinline__ float comp_wave_sum(float value) {
#pragma unroll
    for (int off = 32; off > 0; off /= 2) value += __shfl_xor(value, off, 64);
    return value;
}

__device__ __forceinline__ float comp_load_scalar(
    const void* ptr, int is_f32, size_t idx) {
    if (is_f32) return reinterpret_cast<const float*>(ptr)[idx];
    return comp_bf2f(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

__device__ __forceinline__ bool comp_slot_valid(
    int slot, int rank, int overlap,
    const uint16_t* prior_kv, const void* prior_gate) {
    if (overlap && slot < rank) return prior_kv != nullptr && prior_gate != nullptr;
    return true;
}

__device__ __forceinline__ float comp_slot_gate(
    int slot, int d, int rank, int head_dim, int overlap,
    const void* cur_gate, int cur_gate_is_f32, int gate_row_stride, int gate_col_offset,
    const void* prior_gate, int prior_gate_is_f32) {
    if (overlap && slot < rank) {
        return comp_load_scalar(
            prior_gate, prior_gate_is_f32,
            static_cast<size_t>(slot) * head_dim + d);
    }
    const int s = overlap ? (slot - rank) : slot;
    return comp_load_scalar(
        cur_gate, cur_gate_is_f32,
        static_cast<size_t>(s) * gate_row_stride + gate_col_offset + d);
}

__device__ __forceinline__ float comp_slot_kv(
    int slot, int d, int rank, int head_dim, int overlap,
    const uint16_t* cur_kv, int kv_row_stride, int kv_col_offset,
    const uint16_t* prior_kv) {
    if (overlap && slot < rank) {
        return comp_bf2f(prior_kv[static_cast<size_t>(slot) * head_dim + d]);
    }
    const int s = overlap ? (slot - rank) : slot;
    return comp_bf2f(cur_kv[static_cast<size_t>(s) * kv_row_stride + kv_col_offset + d]);
}

// One block processes the full head, with each thread covering one or two dimensions.
__global__ __launch_bounds__(COMP_BLOCK_SIZE) void compress_window_kernel(
    const uint16_t* __restrict__ cur_kv,   // chunk view, bf16
    int kv_row_stride, int kv_col_offset,
    const void* __restrict__ cur_gate,     // chunk view (bias already added)
    int cur_gate_is_f32, int gate_row_stride, int gate_col_offset,
    const uint16_t* __restrict__ prior_kv, // [rank, D] bf16 or null
    const void* __restrict__ prior_gate,   // [rank, D] bf16/f32 or null
    int prior_gate_is_f32,
    const float* __restrict__ norm_weight, // [D] f32
    const uint16_t* __restrict__ cos_buf,  // [32] bf16
    const uint16_t* __restrict__ sin_buf,  // [32] bf16
    uint16_t* __restrict__ out,            // [1,1,D] bf16
    int rank, int head_dim, int overlap, float eps) {
    __shared__ float sx[512];
    __shared__ float s_wave[COMP_MAX_WAVES];
    __shared__ float s_total;

    const int tid = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;
    const int nwaves = blockDim.x / 64;
    const int slots = overlap ? 2 * rank : rank;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float mx = -1.0e30f;
        for (int slot = 0; slot < slots; ++slot) {
            if (!comp_slot_valid(slot, rank, overlap, prior_kv, prior_gate)) continue;
            mx = fmaxf(mx, comp_slot_gate(slot, d, rank, head_dim, overlap,
                cur_gate, cur_gate_is_f32, gate_row_stride, gate_col_offset,
                prior_gate, prior_gate_is_f32));
        }
        float sum = 0.0f;
        for (int slot = 0; slot < slots; ++slot) {
            if (!comp_slot_valid(slot, rank, overlap, prior_kv, prior_gate)) continue;
            const float g = comp_slot_gate(slot, d, rank, head_dim, overlap,
                cur_gate, cur_gate_is_f32, gate_row_stride, gate_col_offset,
                prior_gate, prior_gate_is_f32);
            sum += expf(g - mx);
        }
        float acc = 0.0f;
        for (int slot = 0; slot < slots; ++slot) {
            if (!comp_slot_valid(slot, rank, overlap, prior_kv, prior_gate)) continue;
            const float g = comp_slot_gate(slot, d, rank, head_dim, overlap,
                cur_gate, cur_gate_is_f32, gate_row_stride, gate_col_offset,
                prior_gate, prior_gate_is_f32);
            const float w = expf(g - mx) / sum;
            // Match eager: softmax(fp32) -> bf16; bf16 mul rounds product.
            const float w_bf = comp_round_bf(w);
            const float kvf = comp_slot_kv(slot, d, rank, head_dim, overlap,
                cur_kv, kv_row_stride, kv_col_offset, prior_kv);
            acc += comp_round_bf(kvf * w_bf);
        }
        sx[d] = comp_round_bf(acc);  // bf16 sum boundary before kv_norm
    }
    __syncthreads();

    // Weighted RMSNorm over head_dim (kv_norm returns input dtype bf16).
    float local_sq = 0.0f;
    for (int j = tid; j < head_dim; j += blockDim.x) local_sq += sx[j] * sx[j];
    local_sq = comp_wave_sum(local_sq);
    if (lane == 0) s_wave[wave] = local_sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < nwaves; ++w) total += s_wave[w];
        s_total = total;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_total / static_cast<float>(head_dim) + eps);
    for (int j = tid; j < head_dim; j += blockDim.x) {
        const float x = sx[j] * inv_rms;
        const float y = norm_weight[j] * x;
        sx[j] = comp_round_bf(y);
    }
    __syncthreads();

    // Partial interleaved RoPE on trailing 64 dims (32 pairs).
    const int rope_start = head_dim - COMP_ROPE_DIM;
    for (int j = tid; j < head_dim; j += blockDim.x) {
        if (j < rope_start) {
            out[j] = comp_f2bf(sx[j]);
            continue;
        }
        const int rel = j - rope_start;
        if ((rel & 1) == 0) {
            const int pair = rel / 2;
            const float c = comp_bf2f(cos_buf[pair]);
            const float s = comp_bf2f(sin_buf[pair]);
            const float x0 = sx[j];
            const float x1 = sx[j + 1];
            out[j] = comp_f2bf(x0 * c - x1 * s);
            out[j + 1] = comp_f2bf(x1 * c + x0 * s);
        }
    }
}
