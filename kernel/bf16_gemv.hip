// bf16_gemv.hip — gfx936 decode BF16 GEMV for linear projections
// y[row] = dot(W[row, :], x[group]) for a single token (T=1).
// One wavefront (64 lanes) per output row, 4 waves per block; x cached in LDS.
// Supports grouped output projection: rows split into groups of rows_per_group,
// each group uses x[group * cols ...]. K must be a multiple of 8 and <= 8192.

#include <hip/hip_runtime.h>
#include <stdint.h>

constexpr int GEMV_WAVE_SIZE = 64;
constexpr int GEMV_BLOCK_SIZE = 256;
constexpr int GEMV_WAVES_PER_BLOCK = GEMV_BLOCK_SIZE / GEMV_WAVE_SIZE;  // 4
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

__device__ __forceinline__ float gemv_dot8_bf16(uint4 wv, uint4 xv) {
    float acc = 0.0f;
#pragma unroll
    for (int word = 0; word < 4; ++word) {
        uint32_t wword = (word == 0) ? wv.x : (word == 1) ? wv.y : (word == 2) ? wv.z : wv.w;
        uint32_t xword = (word == 0) ? xv.x : (word == 1) ? xv.y : (word == 2) ? xv.z : xv.w;
        acc += gemv_bf2f(static_cast<uint16_t>(wword & 0xffffu))
             * gemv_bf2f(static_cast<uint16_t>(xword & 0xffffu));
        acc += gemv_bf2f(static_cast<uint16_t>(wword >> 16))
             * gemv_bf2f(static_cast<uint16_t>(xword >> 16));
    }
    return acc;
}

__global__ void bf16_gemv_kernel(
    const uint16_t* __restrict__ weight,  // [rows, cols] bf16 row-major
    const uint16_t* __restrict__ x,       // [groups, cols] bf16
    uint16_t* __restrict__ y,             // [rows] bf16
    int rows, int cols, int rows_per_group) {
    __shared__ __align__(16) uint16_t sx[GEMV_MAX_K];
    const int tid = threadIdx.x;
    const int lane = tid % GEMV_WAVE_SIZE;
    const int wave = tid / GEMV_WAVE_SIZE;
    const int row_base = static_cast<int>(blockIdx.x) * GEMV_WAVES_PER_BLOCK;
    const int group = rows_per_group > 0 ? row_base / rows_per_group : 0;
    const uint16_t* xsrc = x + static_cast<size_t>(group) * cols;

    for (int k = tid; k < cols; k += blockDim.x) sx[k] = xsrc[k];
    __syncthreads();

    const int row = row_base + wave;
    if (row >= rows) return;

    const uint16_t* wrow = weight + static_cast<size_t>(row) * cols;
    float acc = 0.0f;
    int k = 0;
    for (; k + GEMV_WAVE_SIZE * 8 <= cols; k += GEMV_WAVE_SIZE * 8) {
        const int off = k + lane * 8;
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + off);
        const uint4 xv = *reinterpret_cast<const uint4*>(sx + off);
        acc += gemv_dot8_bf16(wv, xv);
    }
    for (int kk = k + lane; kk < cols; kk += GEMV_WAVE_SIZE) {
        acc += gemv_bf2f(wrow[kk]) * gemv_bf2f(sx[kk]);
    }
    acc = gemv_wave_sum(acc);
    if (lane == 0) y[row] = gemv_f2bf(acc);
}
