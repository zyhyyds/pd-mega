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

// grid = 1, block = 256.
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
    const int tid = threadIdx.x;

    if (tid == 0) {
        const float pre_scale = scale[0];
        const float post_scale = scale[1];
        const float comb_scale = scale[2];

        for (int n = 0; n < HC_MULT; ++n) {
            const float v = mixes[n] * pre_scale + base[n];
            pre[n] = 1.0f / (1.0f + expf(-v)) + eps;
        }
        for (int n = 0; n < HC_MULT; ++n) {
            const float v = mixes[HC_MULT + n] * post_scale + base[HC_MULT + n];
            const float sig = 1.0f / (1.0f + expf(-v));
            post_out[n] = 2.0f * sig;
        }

        float comb[HC_MULT][HC_MULT];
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
            for (int j = 0; j < HC_MULT; ++j) comb[i][j] = vals[j] / row_sum + eps;
        }
        // First column normalization (dim=-2): sum over i for each j.
        for (int j = 0; j < HC_MULT; ++j) {
            float col_sum = 0.0f;
            for (int i = 0; i < HC_MULT; ++i) col_sum += comb[i][j];
            col_sum += eps;
            for (int i = 0; i < HC_MULT; ++i) comb[i][j] /= col_sum;
        }
        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            // Row normalize (dim=-1).
            for (int i = 0; i < HC_MULT; ++i) {
                float row_sum = 0.0f;
                for (int j = 0; j < HC_MULT; ++j) row_sum += comb[i][j];
                row_sum += eps;
                for (int j = 0; j < HC_MULT; ++j) comb[i][j] /= row_sum;
            }
            // Column normalize (dim=-2).
            for (int j = 0; j < HC_MULT; ++j) {
                float col_sum = 0.0f;
                for (int i = 0; i < HC_MULT; ++i) col_sum += comb[i][j];
                col_sum += eps;
                for (int i = 0; i < HC_MULT; ++i) comb[i][j] /= col_sum;
            }
        }
        for (int i = 0; i < HC_MULT; ++i)
            for (int j = 0; j < HC_MULT; ++j)
                comb_out[i * HC_MULT + j] = comb[i][j];
    }
    __syncthreads();

    for (int d = tid; d < HC_HIDDEN; d += blockDim.x) {
        float acc = 0.0f;
#pragma unroll
        for (int n = 0; n < HC_MULT; ++n) {
            acc += pre[n] * hc_bf2f(streams[static_cast<size_t>(n) * HC_HIDDEN + d]);
        }
        collapsed[d] = hc_f2bf(acc);
    }
}
