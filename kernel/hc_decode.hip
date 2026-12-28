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
// Per-thread K order is identical to the original kernel; the loop is unrolled
// 16x with loads batched ahead of the dependent FMAs to expose 16 outstanding
// loads per thread while keeping the sums bitwise identical.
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
    int k = tid;
    for (; k + 15 * 256 < HC_FLAT; k += 16 * 256) {
        float xv[16];
        float wv[16];
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int kk = k + u * 256;
            xv[u] = hc_bf2f(streams[kk]);
            wv[u] = wrow[kk];
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            dot += xv[u] * wv[u];
            square += xv[u] * xv[u];
        }
    }
    for (; k < HC_FLAT; k += 256) {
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
// Block 0 computes post/comb: the 4x4 Sinkhorn runs on the first 16 lanes of
// wave 0 with register shuffles (no per-iteration barriers); every block
// computes pre and collapses its own 256-wide slice.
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

    if (tid < HC_MULT) {
        const float v = mixes[tid] * scale[0] + base[tid];
        pre[tid] = 1.0f / (1.0f + expf(-v)) + eps;
        if (blockIdx.x == 0) {
            const float pv = mixes[HC_MULT + tid] * scale[1] + base[HC_MULT + tid];
            const float sig = 1.0f / (1.0f + expf(-pv));
            post_out[tid] = 2.0f * sig;
        }
    }

    if (blockIdx.x == 0 && tid < 64) {
        const int lane = tid & 15;
        const int row = lane / HC_MULT;
        const int col = lane % HC_MULT;
        const int row_base = row * HC_MULT;
        const int comb_offset = 2 * HC_MULT;
        const float comb_scale = scale[2];
        const int idx = comb_offset + lane;
        float v = mixes[idx] * comb_scale + base[idx];
        const float r0 = __shfl(v, row_base + 0, 64);
        const float r1 = __shfl(v, row_base + 1, 64);
        const float r2 = __shfl(v, row_base + 2, 64);
        const float r3 = __shfl(v, row_base + 3, 64);
        float row_max = -1.0e30f;
        row_max = fmaxf(row_max, r0);
        row_max = fmaxf(row_max, r1);
        row_max = fmaxf(row_max, r2);
        row_max = fmaxf(row_max, r3);
        const float e = expf(v - row_max);
        const float e0 = __shfl(e, row_base + 0, 64);
        const float e1 = __shfl(e, row_base + 1, 64);
        const float e2 = __shfl(e, row_base + 2, 64);
        const float e3 = __shfl(e, row_base + 3, 64);
        float row_sum = 0.0f;
        row_sum += e0;
        row_sum += e1;
        row_sum += e2;
        row_sum += e3;
        float x = e / row_sum + eps;
        float col_sum = 0.0f;
        col_sum += __shfl(x, col + 0 * HC_MULT, 64);
        col_sum += __shfl(x, col + 1 * HC_MULT, 64);
        col_sum += __shfl(x, col + 2 * HC_MULT, 64);
        col_sum += __shfl(x, col + 3 * HC_MULT, 64);
        x = x / (col_sum + eps);
        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            float rs = 0.0f;
            rs += __shfl(x, row_base + 0, 64);
            rs += __shfl(x, row_base + 1, 64);
            rs += __shfl(x, row_base + 2, 64);
            rs += __shfl(x, row_base + 3, 64);
            x = x / (rs + eps);
            float cs = 0.0f;
            cs += __shfl(x, col + 0 * HC_MULT, 64);
            cs += __shfl(x, col + 1 * HC_MULT, 64);
            cs += __shfl(x, col + 2 * HC_MULT, 64);
            cs += __shfl(x, col + 3 * HC_MULT, 64);
            x = x / (cs + eps);
        }
        if (tid < 16) comb_out[tid] = x;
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

// Fused hc_finalize + RMSNorm of the collapsed row. grid = 1, block = 256.
// Each thread owns 16 strided hidden elements (tid + 256*j), preserving the
// original collapse and RMSNorm summation orders. The collapsed value is
// rounded to BF16 before squaring/normalizing to match the two-kernel path.
__global__ void hc_finalize_norm_kernel(
    const uint16_t* __restrict__ streams,  // [4, 4096] bf16
    const float* __restrict__ mixes,       // [24] f32
    const float* __restrict__ base,        // [24] f32
    const float* __restrict__ scale,       // [3] f32
    float eps, int sinkhorn_iters,
    const void* __restrict__ norm_weight,  // [4096] bf16 or f32
    int norm_is_bf16, float norm_eps,
    float* __restrict__ post_out,          // [4] f32
    float* __restrict__ comb_out,          // [4, 4] f32
    uint16_t* __restrict__ out) {          // normalized collapsed [4096] bf16
    constexpr int N = HC_HIDDEN;
    constexpr int STEP = 256;
    constexpr int PER = N / STEP;  // 16
    __shared__ float pre[HC_MULT];
    __shared__ float s_sum[4];
    const int tid = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;

    if (tid < HC_MULT) {
        const float v = mixes[tid] * scale[0] + base[tid];
        pre[tid] = 1.0f / (1.0f + expf(-v)) + eps;
        const float pv = mixes[HC_MULT + tid] * scale[1] + base[HC_MULT + tid];
        const float sig = 1.0f / (1.0f + expf(-pv));
        post_out[tid] = 2.0f * sig;
    }

    if (tid < 64) {
        const int lane16 = tid & 15;
        const int row = lane16 / HC_MULT;
        const int col = lane16 % HC_MULT;
        const int row_base = row * HC_MULT;
        const int comb_offset = 2 * HC_MULT;
        const float comb_scale = scale[2];
        const int idx = comb_offset + lane16;
        float v = mixes[idx] * comb_scale + base[idx];
        const float r0 = __shfl(v, row_base + 0, 64);
        const float r1 = __shfl(v, row_base + 1, 64);
        const float r2 = __shfl(v, row_base + 2, 64);
        const float r3 = __shfl(v, row_base + 3, 64);
        float row_max = -1.0e30f;
        row_max = fmaxf(row_max, r0);
        row_max = fmaxf(row_max, r1);
        row_max = fmaxf(row_max, r2);
        row_max = fmaxf(row_max, r3);
        const float e = expf(v - row_max);
        const float e0 = __shfl(e, row_base + 0, 64);
        const float e1 = __shfl(e, row_base + 1, 64);
        const float e2 = __shfl(e, row_base + 2, 64);
        const float e3 = __shfl(e, row_base + 3, 64);
        float row_sum = 0.0f;
        row_sum += e0;
        row_sum += e1;
        row_sum += e2;
        row_sum += e3;
        float x = e / row_sum + eps;
        float col_sum = 0.0f;
        col_sum += __shfl(x, col + 0 * HC_MULT, 64);
        col_sum += __shfl(x, col + 1 * HC_MULT, 64);
        col_sum += __shfl(x, col + 2 * HC_MULT, 64);
        col_sum += __shfl(x, col + 3 * HC_MULT, 64);
        x = x / (col_sum + eps);
        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            float rs = 0.0f;
            rs += __shfl(x, row_base + 0, 64);
            rs += __shfl(x, row_base + 1, 64);
            rs += __shfl(x, row_base + 2, 64);
            rs += __shfl(x, row_base + 3, 64);
            x = x / (rs + eps);
            float cs = 0.0f;
            cs += __shfl(x, col + 0 * HC_MULT, 64);
            cs += __shfl(x, col + 1 * HC_MULT, 64);
            cs += __shfl(x, col + 2 * HC_MULT, 64);
            cs += __shfl(x, col + 3 * HC_MULT, 64);
            x = x / (cs + eps);
        }
        if (tid < 16) comb_out[tid] = x;
    }
    __syncthreads();

    float vals[PER];
    float sq = 0.0f;
#pragma unroll 1
    for (int j = 0; j < PER; ++j) {
        const int d = tid + j * STEP;
        float acc = 0.0f;
#pragma unroll
        for (int n = 0; n < HC_MULT; ++n) {
            acc += pre[n] * hc_bf2f(streams[static_cast<size_t>(n) * N + d]);
        }
        const float c = hc_bf2f(hc_f2bf(acc));
        vals[j] = c;
        sq += c * c;
    }
    sq = hc_wave_sum(sq);
    if (lane == 0) s_sum[wave] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) total += s_sum[w];
        s_sum[0] = rsqrtf(total / static_cast<float>(N) + norm_eps);
    }
    __syncthreads();
    const float norm_scale = s_sum[0];
    const uint16_t* wb = static_cast<const uint16_t*>(norm_weight);
    const float* wf = static_cast<const float*>(norm_weight);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int d = tid + j * STEP;
        const float w = norm_is_bf16 ? hc_bf2f(wb[d]) : wf[d];
        out[d] = hc_f2bf(vals[j] * norm_scale * w);
    }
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
// grid = 1, block = 256. Pass 1 keeps the original per-thread summation order
// (unrolled 8x with prefetched loads); pass 2 is vectorized when aligned.
__device__ __forceinline__ uint4 hc_norm8_bf16(uint4 xv, uint4 wv, float scale) {
    const uint16_t xb[8] = {
        static_cast<uint16_t>(xv.x), static_cast<uint16_t>(xv.x >> 16),
        static_cast<uint16_t>(xv.y), static_cast<uint16_t>(xv.y >> 16),
        static_cast<uint16_t>(xv.z), static_cast<uint16_t>(xv.z >> 16),
        static_cast<uint16_t>(xv.w), static_cast<uint16_t>(xv.w >> 16),
    };
    const uint16_t wb[8] = {
        static_cast<uint16_t>(wv.x), static_cast<uint16_t>(wv.x >> 16),
        static_cast<uint16_t>(wv.y), static_cast<uint16_t>(wv.y >> 16),
        static_cast<uint16_t>(wv.z), static_cast<uint16_t>(wv.z >> 16),
        static_cast<uint16_t>(wv.w), static_cast<uint16_t>(wv.w >> 16),
    };
    uint16_t out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = hc_f2bf(hc_bf2f(xb[j]) * scale * hc_bf2f(wb[j]));
    }
    uint4 r;
    r.x = static_cast<uint32_t>(out[0]) | (static_cast<uint32_t>(out[1]) << 16);
    r.y = static_cast<uint32_t>(out[2]) | (static_cast<uint32_t>(out[3]) << 16);
    r.z = static_cast<uint32_t>(out[4]) | (static_cast<uint32_t>(out[5]) << 16);
    r.w = static_cast<uint32_t>(out[6]) | (static_cast<uint32_t>(out[7]) << 16);
    return r;
}

__device__ __forceinline__ uint4 hc_norm8_f32(
    uint4 xv, float4 w0, float4 w1, float scale) {
    const uint16_t xb[8] = {
        static_cast<uint16_t>(xv.x), static_cast<uint16_t>(xv.x >> 16),
        static_cast<uint16_t>(xv.y), static_cast<uint16_t>(xv.y >> 16),
        static_cast<uint16_t>(xv.z), static_cast<uint16_t>(xv.z >> 16),
        static_cast<uint16_t>(xv.w), static_cast<uint16_t>(xv.w >> 16),
    };
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint16_t out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[j] = hc_f2bf(hc_bf2f(xb[j]) * scale * wf[j]);
    }
    uint4 r;
    r.x = static_cast<uint32_t>(out[0]) | (static_cast<uint32_t>(out[1]) << 16);
    r.y = static_cast<uint32_t>(out[2]) | (static_cast<uint32_t>(out[3]) << 16);
    r.z = static_cast<uint32_t>(out[4]) | (static_cast<uint32_t>(out[5]) << 16);
    r.w = static_cast<uint32_t>(out[6]) | (static_cast<uint32_t>(out[7]) << 16);
    return r;
}

__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const void* __restrict__ weight,
    int weight_is_bf16,
    uint16_t* __restrict__ y,
    int n, float eps) {
    constexpr int RMS_WAVE = 64;
    constexpr int RMS_WAVES = 4;  // block = 256
    constexpr int RMS_STEP = 256;
    __shared__ float s_sum[RMS_WAVES];
    const int tid = threadIdx.x;
    const int lane = tid % RMS_WAVE;
    const int wave = tid / RMS_WAVE;
    float sum = 0.0f;
    int i = tid;
    for (; i + 7 * RMS_STEP < n; i += 8 * RMS_STEP) {
        uint16_t bv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) bv[u] = x[i + u * RMS_STEP];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float v = hc_bf2f(bv[u]);
            sum += v * v;
        }
    }
    for (; i < n; i += RMS_STEP) {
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
    const bool aligned = ((reinterpret_cast<uintptr_t>(x)
        | reinterpret_cast<uintptr_t>(weight)
        | reinterpret_cast<uintptr_t>(y)) & 15u) == 0;
    const int nv = n / 8;
    if (aligned) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        uint4* y4 = reinterpret_cast<uint4*>(y);
        if (weight_is_bf16) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16);
            for (int v = tid; v < nv; v += blockDim.x) {
                y4[v] = hc_norm8_bf16(x4[v], w4[v], scale);
            }
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_f32);
            for (int v = tid; v < nv; v += blockDim.x) {
                y4[v] = hc_norm8_f32(x4[v], w4[2 * v], w4[2 * v + 1], scale);
            }
        }
    }
    const int start = aligned ? nv * 8 : 0;
    for (int k = start + tid; k < n; k += blockDim.x) {
        const float w = weight_is_bf16 ? hc_bf2f(w_bf16[k]) : w_f32[k];
        y[k] = hc_f2bf(hc_bf2f(x[k]) * scale * w);
    }
}
