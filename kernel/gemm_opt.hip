// gemm_opt.hip — 阶段 2：decode 场景优化的 GEMM1/GEMM2 kernel
// 问题：原 gemm1 grid=R（decode 单 token 仅 6 block，80 CU 利用率 7.5%），
//       且每线程串行 H 循环（4096 次标量读，无向量化）。
// 优化：warp-per-output + shuffle 归约 + 向量化读（uint4×2 = 128B/lane）
//       grid=(R, ceil(I/8))：decode 时 (6, 160) = 960 block，并行度 ×160。
//
// 编译: /opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -o test_gemm_opt test_gemm_opt.hip

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CK(x) do { hipError_t e_=(x); if(e_!=hipSuccess){ \
  printf("HIP ERR %s@%d: %s\n",#x,__LINE__,hipGetErrorString(e_)); exit(1);} } while(0)



// 向量化读 4 个 bf16（uint4 = 8B）并转 f32 累加
__device__ __forceinline__ float dot8(const uint16_t* __restrict__ w,
                                      const uint16_t* __restrict__ x,
                                      int k0, int k1) {
    float acc = 0.f;
    int k = k0;
    // 对齐保护: k0 未对齐 8 元素的部分用标量（uint4 读需 16B 对齐）
    for (; k < k1 && ((k - k0) % 8 != 0 || ((uintptr_t)(w + k) & 15) || ((uintptr_t)(x + k) & 15)); ++k)
        acc += bf2f(w[k]) * bf2f(x[k]);
    for (; k + 8 <= k1; k += 8) {
        // uint4 读 8 个 bf16（16B）
        const uint4* w4 = reinterpret_cast<const uint4*>(w + k);
        const uint4* x4 = reinterpret_cast<const uint4*>(x + k);
        uint4 wa = *w4, xb = *x4;
        acc += bf2f(wa.x & 0xFFFF) * bf2f(xb.x & 0xFFFF)
             + bf2f(wa.x >> 16)     * bf2f(xb.x >> 16)
             + bf2f(wa.y & 0xFFFF) * bf2f(xb.y & 0xFFFF)
             + bf2f(wa.y >> 16)     * bf2f(xb.y >> 16)
             + bf2f(wa.z & 0xFFFF) * bf2f(xb.z & 0xFFFF)
             + bf2f(wa.z >> 16)     * bf2f(xb.z >> 16)
             + bf2f(wa.w & 0xFFFF) * bf2f(xb.w & 0xFFFF)
             + bf2f(wa.w >> 16)     * bf2f(xb.w >> 16);
    }
    for (; k < k1; ++k) acc += bf2f(w[k]) * bf2f(x[k]);
    return acc;
}

// warp 内 f32 归约（wave64：6 步 shuffle）
__device__ __forceinline__ float warp_reduce(float v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1)
        v += __shfl_xor(v, off, 64);
    return v;
}

// ---------- 优化版 GEMM1 + SwiGLU（decode/通用场景） ----------
// grid=(R, ceil(I/8))，block=256（8 warp）
// 每 warp 负责一个输出 col：gate=wg[col*H..], up=wu[col*H..]（各 H 个 bf16）
// lane l 处理 k 段 [l*(H/64), (l+1)*(H/64))，读 w 128B 向量化
// x 行缓存 LDS（8KB for H=4096），warp 内 shuffle 归约
__global__ void moe_gemm1_opt(
    const uint16_t* __restrict__ X,       // [T,H] bf16
    const int* __restrict__ sorted_tok,   // [R]
    const int* __restrict__ eoff,         // [E+1]
    int E, int R, int H, int I, int K,
    const uint16_t* __restrict__ W12,     // [E,2I,H]
    uint16_t* __restrict__ Act)           // [R,I]
{
    // H=4096 bf16 = 8KB LDS
    __shared__ __attribute__((aligned(16))) uint16_t sxr[4096];

    int p = blockIdx.x;                     // 路由行
    int col_block = blockIdx.y;             // 8 列一组
    int warp = threadIdx.x / 64;      // wave64: 256 线程 = 4 warp
    int lane = threadIdx.x % 64;
    int col = col_block * 4 + warp;   // 每 block 4 列
    if (col >= I) return;

    // 定位 expert（每 block 的 p 固定，一次二分）
    __shared__ int s_e, s_t;
    if (threadIdx.x == 0) {
        int lo = 0, hi = E;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (eoff[mid + 1] <= p) lo = mid + 1; else hi = mid; }
        s_e = lo; s_t = sorted_tok[p] / K;
    }
    __syncthreads();
    int e = s_e, t = s_t;
    if (e >= E || eoff[e] == eoff[e + 1]) return;

    // x[t] 行缓存 LDS（协作：256 线程拷 4096 bf16 = 每线程 16）
    const uint16_t* xrow = X + (size_t)t * H;
    for (int k = threadIdx.x; k < H; k += blockDim.x) sxr[k] = xrow[k];
    __syncthreads();

    // lane 段
    int seg = (H + 63) / 64;               // 每 lane 的 k 数量
    int k0 = lane * seg, k1 = min(k0 + seg, H);

    const uint16_t* wg = W12 + (size_t)e * 2 * I * H + (size_t)col * H;
    const uint16_t* wu = wg + (size_t)I * H;

    float g = dot8(wg, sxr, k0, k1);
    float u = dot8(wu, sxr, k0, k1);
    g = warp_reduce(g);
    u = warp_reduce(u);

    if (lane == 0) {
        g = fminf(g, 10.0f);
        u = fminf(fmaxf(u, -10.0f), 10.0f);
        Act[(size_t)p * I + col] = f2bf(g / (1.0f + expf(-g)) * u);
    }
}

// ---------- 优化版 GEMM2（同结构：warp-per-output） ----------
// grid=(R, ceil(H/8))，每 warp 1 输出 h，读 Wout[e][h] 行 I 个 bf16
__global__ void moe_gemm2_opt(
    const uint16_t* __restrict__ Act,     // [R,I]
    const int* __restrict__ sorted_tok,   // [R]
    const int* __restrict__ eoff,         // [E+1]
    int E, int R, int H, int I, int K,
    const uint16_t* __restrict__ Wout,    // [E,H,I]
    float* __restrict__ Rout)             // [R,H] f32
{
    int p = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;   // 每线程 1 输出列
    if (col >= H) return;

    int lo = 0, hi = E;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (eoff[mid + 1] <= p) lo = mid + 1; else hi = mid; }
    int e = lo;
    if (e >= E || eoff[e] == eoff[e + 1]) { Rout[(size_t)p * H + col] = 0.f; return; }

    const uint16_t* arow = Act + (size_t)p * I;
    const uint16_t* w = Wout + (size_t)e * H * I + (size_t)col * I;

    // uint4 向量化串行读（行内 16B 连续）
    float acc = 0.f;
    int kk = 0;
    for (; kk + 8 <= I; kk += 8) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w + kk);
        const uint4* a4 = reinterpret_cast<const uint4*>(arow + kk);
        uint4 wa = *w4, xa = *a4;
        acc += bf2f(wa.x & 0xFFFF) * bf2f(xa.x & 0xFFFF)
             + bf2f(wa.x >> 16)     * bf2f(xa.x >> 16)
             + bf2f(wa.y & 0xFFFF) * bf2f(xa.y & 0xFFFF)
             + bf2f(wa.y >> 16)     * bf2f(xa.y >> 16)
             + bf2f(wa.z & 0xFFFF) * bf2f(xa.z & 0xFFFF)
             + bf2f(wa.z >> 16)     * bf2f(xa.z >> 16)
             + bf2f(wa.w & 0xFFFF) * bf2f(xa.w & 0xFFFF)
             + bf2f(wa.w >> 16)     * bf2f(xa.w >> 16);
    }
    for (; kk < I; ++kk) acc += bf2f(w[kk]) * bf2f(arow[kk]);
    Rout[(size_t)p * H + col] = acc;
}
