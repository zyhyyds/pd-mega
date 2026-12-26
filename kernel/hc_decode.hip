// hc_decode.hip — gfx936 fused Hyper-Connection (mHC) decode for T=1.
// Replaces eager DeepseekV4HyperConnection.forward precompute + collapse:
//   1) hc_project_kernel: RMS-normalizes the 4x4096 streams and projects 24 weights
//   2) hc_finalize_kernel: pre/post/comb affine + 4x4 softmax + Sinkhorn-Knopp,
//      writes post/comb, and collapses the 4 streams into one bf16 hidden row.
// Model constants: hc_mult=4, hidden_size=4096, projection outputs 24.

#include <hip/hip_runtime.h>
#include <stdint.h>

constexpr int HC_MULT = 4;
constexpr int HC_HIDDEN = 4096;
constexpr int HC_FLAT = HC_MULT * HC_HIDDEN;  // 16384
constexpr int HC_PROJ = (2 + HC_MULT) * HC_MULT;  // 24

__device__ __forceinline__ float hc_bf2f(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t hc_f2bf(float value) {
    uint32_t u;
    __builtin_memcpy(&u, &value, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(u);
}

__device__ __forceinline__ float hc_wave_sum(float value) {
#pragma unroll
    for (int off = 32; off > 0; off /= 2) value += __shfl_xor(value, off, 64);
    return value;
}

// grid = 24 (one block per projected weight), block = 256 (4 waves).
__global__ void hc_project_kernel(
    const uint16_t* __restrict__ streams,  // [4, 4096] bf16
    const float* __restrict__ fn,          // [24, 16384] f32
    float* __restrict__ mixes,             // [24] f32
    float norm_eps) {
    __shared__ float s_dot[4];
    __shared__ float s_sq[4];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;
    const float* wrow = fn + static_cast<size_t>(row) * HC_FLAT;

    float dot = 0.0f;
    float square = 0.0f;
    for (int k = tid; k < HC_FLAT; k += blockDim.x) {
        const float xv = hc_bf2f(streams[k]);
        dot += xv * wrow[k];
        square += xv * xv;
    }
    dot = hc_wave_sum(dot);
    square = hc_wave_sum(square);
    if (lane == 0) {
        s_dot[wave] = dot;
        s_sq[wave] = square;
    }
    __syncthreads();
    if (tid == 0) {
        float total_dot = 0.0f;
        float total_sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            total_dot += s_dot[i];
            total_sq += s_sq[i];
        }
        const float norm = rsqrtf(total_sq / static_cast<float>(HC_FLAT) + norm_eps);
        mixes[row] = total_dot * norm;
    }
}

// grid = ceil(4096 / 256) = 16, block = 256.
// Block 0 computes post/comb with a 16-lane parallel Sinkhorn (double-buffered
// shared memory); every block computes pre and collapses its own 256-wide slice.
__global__ void hc_finalize_kernel(
    const uint16_t* __restrict__ streams,  // [4, 4096] bf16
    const float* __restrict__ mixes,       // [24] f32
    const float* __restrict__ base,        // [24] f32
    const float* __restrict__ scale,       // [3] f32
    float eps, int sinkhorn_iters,
    float* __restrict__ post_out,          // [4] f32
    float* __restrict__ comb_out,          // [4, 4] f32
    uint16_t* __restrict__ collapsed) {    // [4096] bf16
    __shared__ float pre[HC_MULT];
    __shared__ float s_comb[2][HC_MULT * HC_MULT];
    const int tid = threadIdx.x;

    if (tid < HC_MULT) {
        const float v = mixes[tid] * scale[0] + base[tid];
        pre[tid] = 1.0f / (1.0f + expf(-v)) + eps;
    }

    if (blockIdx.x == 0) {
        if (tid == 0) {
            const float post_scale = scale[1];
            const float comb_scale = scale[2];

            for (int n = 0; n < HC_MULT; ++n) {
                const float v = mixes[HC_MULT + n] * post_scale + base[HC_MULT + n];
                const float sig = 1.0f / (1.0f + expf(-v));
                post_out[n] = 2.0f * sig;
            }

            const int comb_offset = 2 * HC_MULT;
            for (int i = 0; i < HC_MULT; ++i) {
                float vals[HC_MULT];
                float row_max = -1.0e30f;
                for (int j = 0; j < HC_MULT; ++j) {
                    const int idx = comb_offset + i * HC_MULT + j;
                    vals[j] = mixes[idx] * comb_scale + base[idx];
                    row_max = fmaxf(row_max, vals[j]);
                }
                float row_sum = 0.0f;
                for (int j = 0; j < HC_MULT; ++j) {
                    vals[j] = expf(vals[j] - row_max);
                    row_sum += vals[j];
                }
                for (int j = 0; j < HC_MULT; ++j)
                    s_comb[0][i * HC_MULT + j] = vals[j] / row_sum + eps;
            }
        }
        __syncthreads();

        int cur = 0;
        if (tid < 16) {
            const int j = tid % HC_MULT;
            float col_sum = 0.0f;
#pragma unroll
            for (int r = 0; r < HC_MULT; ++r) col_sum += s_comb[0][r * HC_MULT + j];
            s_comb[1][tid] = s_comb[0][tid] / (col_sum + eps);
        }
        __syncthreads();
        cur = 1;

        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            if (tid < 16) {
                const int i = tid / HC_MULT;
                float row_sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC_MULT; ++c) row_sum += s_comb[cur][i * HC_MULT + c];
                s_comb[1 - cur][tid] = s_comb[cur][tid] / (row_sum + eps);
            }
            __syncthreads();
            cur = 1 - cur;
            if (tid < 16) {
                const int j = tid % HC_MULT;
                float col_sum = 0.0f;
#pragma unroll
                for (int r = 0; r < HC_MULT; ++r) col_sum += s_comb[cur][r * HC_MULT + j];
                s_comb[1 - cur][tid] = s_comb[cur][tid] / (col_sum + eps);
            }
            __syncthreads();
            cur = 1 - cur;
        }
        if (tid < 16) comb_out[tid] = s_comb[cur][tid];
    }
    __syncthreads();

    const int d = static_cast<int>(blockIdx.x) * blockDim.x + tid;
    if (d >= HC_HIDDEN) return;
    float acc = 0.0f;
#pragma unroll
    for (int n = 0; n < HC_MULT; ++n) {
        acc += pre[n] * hc_bf2f(streams[static_cast<size_t>(n) * HC_HIDDEN + d]);
    }
    collapsed[d] = hc_f2bf(acc);
}

__device__ __forceinline__ float hc_round_bf16(float value) {
    return hc_bf2f(hc_f2bf(value));
}

// Fused mHC residual mixing for T=1:
//   out[k, d] = post[k] * branch[d] + sum_j comb[j, k] * streams[j, d]
// The eager layer casts post/comb to BF16 before the multiply/matmul and rounds
// each intermediate to BF16; mirror those rounding points to stay close to eager.
// grid = ceil(4096 / 256), block = 256.
__global__ void hc_mix_kernel(
    const uint16_t* __restrict__ streams,  // [4, 4096] bf16
    const uint16_t* __restrict__ branch,   // [4096] bf16
    const float* __restrict__ post,        // [4] f32
    const float* __restrict__ comb,        // [4, 4] f32 row-major
    uint16_t* __restrict__ out) {          // [4, 4096] bf16
    __shared__ float s_post[HC_MULT];
    __shared__ float s_comb[HC_MULT * HC_MULT];
    const int tid = threadIdx.x;
    if (tid < HC_MULT) s_post[tid] = hc_round_bf16(post[tid]);
    if (tid < HC_MULT * HC_MULT) s_comb[tid] = hc_round_bf16(comb[tid]);
    __syncthreads();

    const int d = blockIdx.x * blockDim.x + tid;
    if (d >= HC_HIDDEN) return;
    const float b = hc_bf2f(branch[d]);
#pragma unroll
    for (int k = 0; k < HC_MULT; ++k) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < HC_MULT; ++j) {
            acc += s_comb[j * HC_MULT + k]
                * hc_bf2f(streams[static_cast<size_t>(j) * HC_HIDDEN + d]);
        }
        const float term = hc_round_bf16(s_post[k] * b);
        out[static_cast<size_t>(k) * HC_HIDDEN + d] = hc_f2bf(term + hc_round_bf16(acc));
    }
}

// Weighted RMSNorm for one BF16 row with FP32 accumulation, matching
// DeepseekV4RMSNorm.forward. weight may be FP32 or BF16.
// grid = 1, block = 256.
__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const void* __restrict__ weight,
    int weight_is_bf16,
    uint16_t* __restrict__ y,
    int n, float eps) {
    constexpr int RMS_WAVE = 64;
    constexpr int RMS_WAVES = 4;  // block = 256
    __shared__ float s_sum[RMS_WAVES];
    const int tid = threadIdx.x;
    const int lane = tid % RMS_WAVE;
    const int wave = tid / RMS_WAVE;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = hc_bf2f(x[i]);
        sum += v * v;
    }
    sum = hc_wave_sum(sum);
    if (lane == 0) s_sum[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < RMS_WAVES; ++w) total += s_sum[w];
        s_sum[0] = rsqrtf(total / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float scale = s_sum[0];
    const uint16_t* w_bf16 = static_cast<const uint16_t*>(weight);
    const float* w_f32 = static_cast<const float*>(weight);
    for (int i = tid; i < n; i += blockDim.x) {
        const float w = weight_is_bf16 ? hc_bf2f(w_bf16[i]) : w_f32[i];
        y[i] = hc_f2bf(hc_bf2f(x[i]) * scale * w);
    }
}
