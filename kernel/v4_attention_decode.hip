// v4_attention_decode.hip — V4-Flash decode (S=1) fused attention core kernel
//
// Replaces eager core attention on T=1:
//   score[h,t] = q[h] . K[t] * scale + mask[t]
//   p = softmax([score[h,:], sink[h]])   (sink participates in normalization only)
//   out[h] = sum_t p[h,t] * V[t]
//
// K and V are the shared MQA tensor in V4 (same storage), head_dim=512, H=64.
// One wavefront (64 lanes) handles one head; each lane owns 8 head dims and keeps
// q/acc in registers. Online softmax avoids any scratch buffer and reads each KV
// row exactly once. Launch is a single kernel on the current PyTorch stream.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

constexpr int ATTN_WAVE_SIZE = 64;
constexpr int ATTN_HEAD_DIM = 512;
constexpr int ATTN_VEC = ATTN_HEAD_DIM / ATTN_WAVE_SIZE;  // 8
constexpr int ATTN_ROPE_DIM = 64;
constexpr int ATTN_ROPE_PAIRS = ATTN_ROPE_DIM / 2;          // 32
constexpr int ATTN_ROPE_START = ATTN_HEAD_DIM - ATTN_ROPE_DIM;  // 448

__device__ __forceinline__ float attn_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t attn_f32_to_bf16(float value) {
    uint32_t u;
    __builtin_memcpy(&u, &value, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(u);
}

__device__ __forceinline__ float attn_wave_reduce_sum(float value) {
#pragma unroll
    for (int offset = ATTN_WAVE_SIZE / 2; offset > 0; offset /= 2) {
        value += __shfl_xor(value, offset, ATTN_WAVE_SIZE);
    }
    return value;
}

__device__ __forceinline__ float attn_load_mask(
    const void* mask, int t, int mask_is_f32) {
    if (mask == nullptr) return 0.0f;
    if (mask_is_f32) return reinterpret_cast<const float*>(mask)[t];
    return attn_bf16_to_f32(reinterpret_cast<const uint16_t*>(mask)[t]);
}

// Fused weighted/unweighted RMSNorm + partial interleaved RoPE for decode input q
// (64 heads, unweighted) and kv (1 head, weighted). One launch replaces the four
// eager kernels q_b_norm + rope(q) + kv_norm + rope(kv).
__global__ void qkv_norm_rope_kernel(
    const uint16_t* __restrict__ q_in,        // [heads, 512] bf16 (q_b_proj output)
    const uint16_t* __restrict__ kv_in,       // [512] bf16 (kv_proj output)
    const float* __restrict__ kv_weight,      // [512] f32
    const uint16_t* __restrict__ cos_buf,     // [32] bf16
    const uint16_t* __restrict__ sin_buf,     // [32] bf16
    uint16_t* __restrict__ q_out,             // [heads, 512] bf16
    uint16_t* __restrict__ kv_out,            // [512] bf16
    int heads, float eps) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const bool is_kv = (head == heads);
    const uint16_t* src = is_kv ? kv_in : q_in + static_cast<size_t>(head) * ATTN_HEAD_DIM;
    uint16_t* dst = is_kv ? kv_out : q_out + static_cast<size_t>(head) * ATTN_HEAD_DIM;
    const int lane_off = lane * ATTN_VEC;

    float x[ATTN_VEC];
    float square_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ATTN_VEC; ++j) {
        x[j] = attn_bf16_to_f32(src[lane_off + j]);
        square_sum += x[j] * x[j];
    }
    square_sum = attn_wave_reduce_sum(square_sum);
    float inv_rms = rsqrtf(square_sum / static_cast<float>(ATTN_HEAD_DIM) + eps);
    if (!is_kv) inv_rms = attn_bf16_to_f32(attn_f32_to_bf16(inv_rms));
#pragma unroll
    for (int j = 0; j < ATTN_VEC; ++j) {
        x[j] *= inv_rms;
        if (is_kv) x[j] *= kv_weight[lane_off + j];
        // Match the bf16 boundary of eager RMSNorm before applying RoPE.
        x[j] = attn_bf16_to_f32(attn_f32_to_bf16(x[j]));
    }

    if (lane_off >= ATTN_ROPE_START) {
        const int pair_base = (lane_off - ATTN_ROPE_START) / 2;
#pragma unroll
        for (int p = 0; p < ATTN_VEC / 2; ++p) {
            const int pair = pair_base + p;
            const float c = attn_bf16_to_f32(cos_buf[pair]);
            const float s = attn_bf16_to_f32(sin_buf[pair]);
            const float x0 = x[2 * p];
            const float x1 = x[2 * p + 1];
            x[2 * p] = x0 * c - x1 * s;
            x[2 * p + 1] = x1 * c + x0 * s;
        }
    }

#pragma unroll
    for (int j = 0; j < ATTN_VEC; ++j) {
        dst[lane_off + j] = attn_f32_to_bf16(x[j]);
    }
}

__global__ void attention_decode_kernel(
    const uint16_t* __restrict__ q,     // [H, 512] bf16
    const uint16_t* __restrict__ k,     // [L, 512] bf16
    const uint16_t* __restrict__ v,     // [L, 512] bf16
    const void* __restrict__ mask,      // [L] additive mask (bf16 or f32), may be null
    int mask_is_f32,
    const float* __restrict__ sinks,    // [H] f32, may be null
    uint16_t* __restrict__ out,         // [H, 512] bf16
    const uint16_t* __restrict__ out_cos,  // [32] bf16, may be null
    const uint16_t* __restrict__ out_sin,  // [32] bf16, may be null
    int conjugate_rope,
    int heads, int seq_len, float scale,
    const uint16_t* __restrict__ k2,
    const uint16_t* __restrict__ v2,
    const void* __restrict__ mask2,
    int mask2_is_f32,
    int seq_len2) {
    const int head = blockIdx.x * (blockDim.x / ATTN_WAVE_SIZE)
                   + threadIdx.x / ATTN_WAVE_SIZE;
    const int lane = threadIdx.x % ATTN_WAVE_SIZE;
    if (head >= heads) return;

    const int lane_off = lane * ATTN_VEC;
    float qv[ATTN_VEC];
#pragma unroll
    for (int j = 0; j < ATTN_VEC; ++j) {
        qv[j] = attn_bf16_to_f32(q[static_cast<size_t>(head) * ATTN_HEAD_DIM + lane_off + j]);
    }

    float acc[ATTN_VEC];
#pragma unroll
    for (int j = 0; j < ATTN_VEC; ++j) acc[j] = 0.0f;

    float running_max = -1.0e30f;
    float running_sum = 0.0f;
    for (int segment = 0; segment < 2; ++segment) {
        const uint16_t* kseg = segment == 0 ? k : k2;
        const uint16_t* vseg = segment == 0 ? v : v2;
        const void* mseg = segment == 0 ? mask : mask2;
        const int mseg_f32 = segment == 0 ? mask_is_f32 : mask2_is_f32;
        const int len = segment == 0 ? seq_len : seq_len2;
        if (kseg == nullptr || len <= 0) continue;
        const bool same_kv = (kseg == vseg);

        for (int t = 0; t < len; ++t) {
            const float mask_value = attn_load_mask(mseg, t, mseg_f32);
            if (mask_value <= -1.0e30f) continue;

            const uint16_t* krow = kseg + static_cast<size_t>(t) * ATTN_HEAD_DIM + lane_off;
            const uint16_t* vrow = vseg + static_cast<size_t>(t) * ATTN_HEAD_DIM + lane_off;
            float kf[ATTN_VEC];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < ATTN_VEC; ++j) {
                kf[j] = attn_bf16_to_f32(krow[j]);
                dot += qv[j] * kf[j];
            }
            dot = attn_wave_reduce_sum(dot);
            // Match eager dtype boundaries: bf16 matmul output, bf16 scaling,
            // bf16 mask addition before promotion to f32 for the sink softmax.
            const float dot_bf = attn_bf16_to_f32(attn_f32_to_bf16(dot));
            const float scaled = attn_bf16_to_f32(attn_f32_to_bf16(dot_bf * scale));
            float score;
            if (mseg == nullptr || mseg_f32) {
                score = scaled + mask_value;
            } else {
                const float mask_bf = attn_bf16_to_f32(attn_f32_to_bf16(mask_value));
                score = attn_bf16_to_f32(attn_f32_to_bf16(scaled + mask_bf));
            }

            const float new_max = fmaxf(running_max, score);
            const float old_scale = __expf(running_max - new_max);
            const float new_weight = __expf(score - new_max);
            running_sum = running_sum * old_scale + new_weight;
#pragma unroll
            for (int j = 0; j < ATTN_VEC; ++j) {
                const float vv = same_kv ? kf[j] : attn_bf16_to_f32(vrow[j]);
                acc[j] = acc[j] * old_scale + new_weight * vv;
            }
            running_max = new_max;
        }
    }

    if (sinks != nullptr) {
        const float sink_value = sinks[head];
        const float new_max = fmaxf(running_max, sink_value);
        const float old_scale = __expf(running_max - new_max);
        const float sink_weight = __expf(sink_value - new_max);
        running_sum = running_sum * old_scale + sink_weight;
#pragma unroll
        for (int j = 0; j < ATTN_VEC; ++j) acc[j] *= old_scale;
        running_max = new_max;
    }

    const float inv_sum = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    uint16_t* orow = out + static_cast<size_t>(head) * ATTN_HEAD_DIM + lane_off;
    if (out_cos != nullptr && lane_off >= ATTN_ROPE_START) {
        const int pair_base = (lane_off - ATTN_ROPE_START) / 2;
#pragma unroll
        for (int p = 0; p < ATTN_VEC / 2; ++p) {
            const int pair = pair_base + p;
            const float c = attn_bf16_to_f32(out_cos[pair]);
            const float s = attn_bf16_to_f32(out_sin[pair]);
            // Eager rounds the attention output to bf16 before the conjugate
            // output RoPE; mirror that rounding boundary.
            const float x0 = attn_bf16_to_f32(attn_f32_to_bf16(acc[2 * p] * inv_sum));
            const float x1 = attn_bf16_to_f32(attn_f32_to_bf16(acc[2 * p + 1] * inv_sum));
            float y0, y1;
            if (conjugate_rope) {
                y0 = x0 * c + x1 * s;
                y1 = x1 * c - x0 * s;
            } else {
                y0 = x0 * c - x1 * s;
                y1 = x1 * c + x0 * s;
            }
            orow[2 * p] = attn_f32_to_bf16(y0);
            orow[2 * p + 1] = attn_f32_to_bf16(y1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < ATTN_VEC; ++j) {
            orow[j] = attn_f32_to_bf16(acc[j] * inv_sum);
        }
    }
}
