// moe_megakernel.hip — 真正的 persistent megakernel：单 kernel 内完成一层 MoE 的全部 phase
// 基于 persistent_probe.hip 已验证的 grid_barrier 范式（先重置 cnt → fence → 放行 gen）
// phase 0: dispatch (count/plan/scatter)
// phase 1: GEMM1 + SwiGLU（FP8 读时解压 + per-col scale 外置）
// phase 2: GEMM2
// phase 3: combine → 输出
// 全程单 kernel launch，phase 间用设备端 grid_barrier 交接
//
// 编译: /opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -o test_mega test_megakernel.hip

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>

#define CK(x) do { hipError_t e_=(x); if(e_!=hipSuccess){ \
  printf("HIP ERR %s@%d: %s\n",#x,__LINE__,hipGetErrorString(e_)); exit(1);} } while(0)

typedef __hip_bfloat16 bf16;
__device__ __forceinline__ float bf2f(uint16_t v) {
    return __uint_as_float((uint32_t)v << 16);
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1)
        v += __shfl_xor(v, off, 64);
    return v;
}

// E4M3 → f32：正规位构造；次正规用 256 项 bf16 表
__device__ __forceinline__ float fp8_dec(unsigned char b, const uint16_t* subtbl) {
    uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    uint32_t em = b & 0x7Fu;
    uint32_t e4 = em >> 3, m4 = em & 7u;
    if (e4 == 0) {
        float v = bf2f(subtbl[m4]);
        return sign ? -v : v;
    }
    return __uint_as_float(sign | ((e4 + 120u) << 23) | (m4 << 20));
}

// ---------- grid barrier（persistent_probe.hip 已验证范式） ----------
__device__ __forceinline__ void grid_barrier(unsigned* cnt, unsigned* gen,
                                              unsigned* s_gen, unsigned expected) {
    __syncthreads();
    __threadfence();
    unsigned entry = *s_gen;
    if (threadIdx.x == 0) {
        unsigned g = atomicAdd(cnt, 1u);
        if (g == expected - 1) {
            *cnt = 0;                 // 先重置计数
            __threadfence();
            *gen = entry + 1;         // 后放行
        }
    }
    if (threadIdx.x == 0) {
        while (*gen < entry + 1) { __threadfence(); }
    }
    __syncthreads();
    if (threadIdx.x == 0) *s_gen = *gen;
    __syncthreads();
}

// ============================================================================
// persistent megakernel：单 block 组完成一层 MoE 的所有 phase
// grid = (nblk)，block = 256（4 warp × 64 lane）
// ============================================================================
__global__ void moe_megakernel(
    const uint16_t* __restrict__ X,          // [T,H] bf16
    const int*      __restrict__ eidx,       // [T,K] int32（全局 expert 编号）
    const float*    __restrict__ topk_w,     // [T,K] f32
    const unsigned char* __restrict__ W12,   // [E,2I,H] fp8
    const float*    __restrict__ scale12,    // [E,2I] f32
    const unsigned char* __restrict__ Wout,  // [E,H,I] fp8
    const float*    __restrict__ scale_wout, // [E,H] f32
    const uint16_t* __restrict__ subtbl,     // [256] E4M3→bf16 表
    uint16_t*       __restrict__ Out,        // [T,H] bf16
    // workspace（全局，跨 phase 复用）
    int* hist, int* eoff, int* cursor,
    int* sorted_tok, float* route_ws, int* inv_pos,
    float* act, float* rout,
    unsigned* bcnt, unsigned* bgen,          // grid barrier
    int E, int R, int H, int I, int K, int T)
{
    __shared__ unsigned s_gen;
    __shared__ __attribute__((aligned(16))) uint16_t sxr[4096];   // x 行缓存
    if (threadIdx.x == 0) s_gen = 0;
    __syncthreads();

    int tid   = threadIdx.x;
    int lane  = tid % 64;
    int warp  = tid / 64;
    int gtid  = blockIdx.x * blockDim.x + tid;   // 全局线程号
    int nthr  = gridDim.x * blockDim.x;
    int nwarps = gridDim.x * 4;
    int nblk  = gridDim.x;

    // ===== phase 0a: hist 清零 =====
    if (gtid == 0) {
        for (int e = 0; e < E; ++e) hist[e] = 0;
    }
    grid_barrier(bcnt, bgen, &s_gen, nblk);

    // ===== phase 0b: count（atomicAdd） =====
    for (int r = gtid; r < R; r += nthr)
        atomicAdd(&hist[eidx[r]], 1);
    grid_barrier(bcnt, bgen, &s_gen, nblk);

    // ===== phase 0c: plan（单线程前缀和 + cursor 清零） =====
    if (gtid == 0) {
        int acc = 0;
        for (int e = 0; e < E; ++e) {
            eoff[e] = acc;
            cursor[e] = 0;
            acc += hist[e];
        }
        eoff[E] = acc;
    }
    grid_barrier(bcnt, bgen, &s_gen, nblk);

    // ===== phase 0d: scatter（按 expert 排序路由行） =====
    for (int r = gtid; r < R; r += nthr) {
        int e = eidx[r];
        volatile int* veoff = eoff;
        int p = veoff[e] + atomicAdd(&cursor[e], 1);   // 全局排序位置 = 该 expert 起始偏移 + 局部序号
        sorted_tok[p] = r;
        route_ws[p] = topk_w[r];
        inv_pos[r] = p;
    }
    grid_barrier(bcnt, bgen, &s_gen, nblk);

    // ===== phase 1: GEMM1 + SwiGLU =====
    // 每 warp 负责一个输出 (p, col)：p = 排序后的路由行，col ∈ [0,I)
    // lane 负责 k 段 [lane*8, lane*8+8)（H=4096 → 64 lane × 64 元素）
    for (int idx = blockIdx.x * 4 + warp; idx < R * I; idx += nwarps) {
        int p = idx / I;
        int col = idx % I;

        // 二分找 expert（p 属于哪个 e）
        int lo = 0, hi = E;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (eoff[mid + 1] <= p) lo = mid + 1; else hi = mid;
        }
        int e = lo;
        if (e >= E) continue;

        volatile int* vsorted = sorted_tok;
        int r = vsorted[p];
        int t = r / K;
        const uint16_t* xrow = X + (size_t)t * H;
        for (int k = tid; k < H; k += blockDim.x) sxr[k] = xrow[k];
        __syncthreads();

        const unsigned char* wg = W12 + ((size_t)e * 2 * I + col) * H;
        const unsigned char* wu = wg + (size_t)I * H;
        float g = 0.f, u = 0.f;
        for (int k = lane * (H / 64); k < (lane + 1) * (H / 64); ++k) {
            float xv = bf2f(sxr[k]);
            g += xv * fp8_dec(wg[k], subtbl);
            u += xv * fp8_dec(wu[k], subtbl);
        }
        g = warp_reduce_sum(g);
        u = warp_reduce_sum(u);
        g *= scale12[(size_t)e * 2 * I + col];
        u *= scale12[(size_t)e * 2 * I + col];
        if (lane == 0) {
            if (p == 0 && col == 0) { act[(size_t)R*I + 0] = g; act[(size_t)R*I + 1] = u; }
            g = fminf(g, 10.0f);
            u = fminf(fmaxf(u, -10.0f), 10.0f);
            act[(size_t)p * I + col] = g / (1.0f + expf(-g)) * u;
        }
        __syncthreads();
    }
    grid_barrier(bcnt, bgen, &s_gen, nblk);

    // ===== phase 2: GEMM2 =====
    // 每线程负责一个 (p, h) 输出，k 维遍历 I（arow/act 为 f32，权重为 fp8）
    for (int idx = gtid; idx < R * H; idx += nthr) {
        int p = idx / H;
        int h = idx % H;
        int lo2 = 0, hi2 = E;
        while (lo2 < hi2) {
            int mid = (lo2 + hi2) >> 1;
            if (eoff[mid + 1] <= p) lo2 = mid + 1; else hi2 = mid;
        }
        int e = lo2;
        if (e >= E) { rout[idx] = 0.f; continue; }

        const volatile float* arow = act + (size_t)p * I;
        const unsigned char* wrow = Wout + ((size_t)e * H + h) * I;
        float acc = 0.f;
        for (int k = 0; k < I; ++k)
            acc += arow[k] * fp8_dec(wrow[k], subtbl);
        rout[idx] = acc * scale_wout[(size_t)e * H + h];
    }
    grid_barrier(bcnt, bgen, &s_gen, nblk);

    // ===== phase 3: combine =====
    // 每线程负责一个 (t, h) 输出，Σ_k rout[p_k, h] × route_w[p_k]
    for (int idx = gtid; idx < T * H; idx += nthr) {
        int t = idx / H;
        int h = idx % H;
        float acc = 0.f;
        volatile int* vinv = inv_pos;
        volatile float* vrw = route_ws;
        volatile float* vrout = rout;
        for (int k = 0; k < K; ++k) {
            int p = vinv[t * K + k];
            acc += vrout[(size_t)p * H + h] * vrw[p];
        }
        float v = acc;
        uint32_t u;
        __builtin_memcpy(&u, &v, 4);
        Out[idx] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}
