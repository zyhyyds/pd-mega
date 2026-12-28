// bf16_gemv.hip — gfx936 decode BF16 GEMV for linear projections
// y[row] = dot(W[row, :], x[group]) for a single token (T=1).
// One wavefront (64 lanes) per output row, 8 waves per block (block=512) with
// 2x unrolled 16-byte loads; x is cached in dynamic shared memory sized to cols
// so small-K projections keep high occupancy. A 4-wave (block=256) fallback is
// used when rows_per_group is not a multiple of 8.
// Supports grouped output projection: rows split into groups of rows_per_group,
// each group uses x[group * cols ...]. K must be a multiple of 8 and <= 8192.

#include <hip/hip_runtime.h>
#include <stdint.h>

constexpr int GEMV_WAVE_SIZE = 64;
constexpr int GEMV_BLOCK_SIZE = 256;
constexpr int GEMV_WAVES_PER_BLOCK = GEMV_BLOCK_SIZE / GEMV_WAVE_SIZE;  // 4 (fallback)
constexpr int GEMV_MAX_K = 8192;

__device__ __forceinline__ float gemv_bf2f(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t gemv_f2bf(float value) {
    uint32_t u;
    __builtin_memcpy(&u, &value, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(u);
}

__device__ __forceinline__ float gemv_wave_sum(float value) {
#pragma unroll
    for (int off = GEMV_WAVE_SIZE / 2; off > 0; off /= 2) {
        value += __shfl_xor(value, off, GEMV_WAVE_SIZE);
    }
    return value;
}

__device__ __forceinline__ void gemv_unpack8(uint4 v, float out[8]) {
    out[0] = gemv_bf2f(static_cast<uint16_t>(v.x));
    out[1] = gemv_bf2f(static_cast<uint16_t>(v.x >> 16));
    out[2] = gemv_bf2f(static_cast<uint16_t>(v.y));
    out[3] = gemv_bf2f(static_cast<uint16_t>(v.y >> 16));
    out[4] = gemv_bf2f(static_cast<uint16_t>(v.z));
    out[5] = gemv_bf2f(static_cast<uint16_t>(v.z >> 16));
    out[6] = gemv_bf2f(static_cast<uint16_t>(v.w));
    out[7] = gemv_bf2f(static_cast<uint16_t>(v.w >> 16));
}

__device__ __forceinline__ float gemv_dot8(uint4 w, const float x[8]) {
    float wf[8];
    gemv_unpack8(w, wf);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc += x[i] * wf[i];
    return acc;
}

// grid = ceil(rows / (WPB * RPW)), block = WPB * 64, dynamic shared = cols * 2 bytes.
template<int RPW, int UNROLL, int WPB>
__global__ void __launch_bounds__(WPB * GEMV_WAVE_SIZE) bf16_gemv_kernel(
    const uint16_t* __restrict__ weight,  // [rows, cols] bf16 row-major
    const uint16_t* __restrict__ x,       // [groups, cols] bf16
    uint16_t* __restrict__ y,             // [rows] bf16
    int rows, int cols, int rows_per_group) {
    extern __shared__ __align__(16) uint16_t sx[];
    const int tid = threadIdx.x;
    const int lane = tid % GEMV_WAVE_SIZE;
    const int wave = tid / GEMV_WAVE_SIZE;
    const int row_base = static_cast<int>(blockIdx.x) * (WPB * RPW);
    const int group = rows_per_group > 0 ? row_base / rows_per_group : 0;
    const uint16_t* xsrc = x + static_cast<size_t>(group) * cols;

    for (int k = tid; k < cols; k += blockDim.x) sx[k] = xsrc[k];
    __syncthreads();

    const int row0 = row_base + wave * RPW;
    if (row0 >= rows) return;
    const uint16_t* wrows[RPW];
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
        const int rr = row0 + r;
        wrows[r] = weight + static_cast<size_t>(rr < rows ? rr : rows - 1) * cols;
    }

    const int step = GEMV_WAVE_SIZE * 8 * UNROLL;
    int k = 0;
    for (; k + step <= cols; k += step) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int off = k + u * GEMV_WAVE_SIZE * 8 + lane * 8;
            const uint4 xv = *reinterpret_cast<const uint4*>(sx + off);
            float xf[8];
            gemv_unpack8(xv, xf);
            uint4 wv[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                wv[r] = *reinterpret_cast<const uint4*>(wrows[r] + off);
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) acc[r] += gemv_dot8(wv[r], xf);
        }
    }
    for (; k + GEMV_WAVE_SIZE * 8 <= cols; k += GEMV_WAVE_SIZE * 8) {
        const int off = k + lane * 8;
        const uint4 xv = *reinterpret_cast<const uint4*>(sx + off);
        float xf[8];
        gemv_unpack8(xv, xf);
        uint4 wv[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            wv[r] = *reinterpret_cast<const uint4*>(wrows[r] + off);
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) acc[r] += gemv_dot8(wv[r], xf);
    }
    for (int kk = k + lane; kk < cols; kk += GEMV_WAVE_SIZE) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row0 + r < rows) {
                acc[r] += gemv_bf2f(wrows[r][kk]) * gemv_bf2f(sx[kk]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = gemv_wave_sum(acc[r]);
        if (lane == 0 && row0 + r < rows) y[row0 + r] = gemv_f2bf(v);
    }
}

inline void launch_bf16_gemv(
    const uint16_t* weight, const uint16_t* x, uint16_t* y,
    int rows, int cols, int rows_per_group, hipStream_t stream) {
    if (rows_per_group <= 0 || (rows_per_group % 8) == 0) {
        constexpr int RPW = 1, UNROLL = 2, WPB = 8;
        const int grid = (rows + WPB * RPW - 1) / (WPB * RPW);
        hipLaunchKernelGGL((bf16_gemv_kernel<RPW, UNROLL, WPB>),
            dim3(grid), dim3(WPB * GEMV_WAVE_SIZE), cols * 2, stream,
            weight, x, y, rows, cols, rows_per_group);
    } else {
        constexpr int RPW = 1, UNROLL = 2, WPB = 4;
        const int grid = (rows + WPB * RPW - 1) / (WPB * RPW);
        hipLaunchKernelGGL((bf16_gemv_kernel<RPW, UNROLL, WPB>),
            dim3(grid), dim3(WPB * GEMV_WAVE_SIZE), cols * 2, stream,
            weight, x, y, rows, cols, rows_per_group);
    }
}
