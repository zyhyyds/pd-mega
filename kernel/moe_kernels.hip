// MoE 前向 kernel 层（从零实现，不依赖任何既有代码）
// 目标：gfx936 / 80 CU / wavefront 64 / LDS 64 KB
// 策略：朴素标量 GEMM（非 MFMA），先保证正确性；MFMA 优化留待后续迭代。
//
// 数据流：
//   eidx[T,K] -> count -> plan -> scatter -> gemm1+swiglu -> gemm2 -> combine -> out[T,H]
// 索引约定：
//   路由索引 r = t*K + k，取值 0..R-1
//   sorted 行 p 属于专家 e，sorted_tok[p] = r
//   route_w[p] 是 p 对应路由的权重
//   combine 时按 r 还原 token t = r/K

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#define BLOCK 256
typedef __hip_bfloat16 bf16;

// bf16 (bits) -> float：bf16 就是 fp32 的高 16 位，低位补 0
__device__ __forceinline__ float bf2f(uint16_t v) {
    return __uint_as_float((uint32_t)v << 16);
}

// float -> bf16 (RNE)：取 fp32 高 16 位，按第 16 位舍入
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return (uint16_t)r;
}

// ---------------------------------------------------------------------------
// 1. count：统计每个专家的路由数
// ---------------------------------------------------------------------------
__global__ void moe_count_kernel(
    const int* __restrict__ eidx, int R, int E, int* __restrict__ hist)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < R) {
        int e = eidx[r];
        if (e >= 0 && e < E) atomicAdd(&hist[e], 1);
    }
}

// ---------------------------------------------------------------------------
// 2. plan：前缀和生成 eoff[E+1]，并清零 cursor[E]
// ---------------------------------------------------------------------------
__global__ void moe_plan_kernel(
    const int* __restrict__ hist, int E,
    int* __restrict__ eoff, int* __restrict__ cursor)
{
    if (threadIdx.x != 0) return;
    int acc = 0;
    eoff[0] = 0;
    for (int e = 0; e < E; ++e) {
        acc += hist[e];
        eoff[e + 1] = acc;
        cursor[e] = 0;
    }
}

// ---------------------------------------------------------------------------
// 3. scatter：按专家重排路由，记录 sorted_tok[p]=r 与 route_w[p]
// ---------------------------------------------------------------------------
__global__ void moe_scatter_kernel(
    const int* __restrict__ eidx,
    const float* __restrict__ topk_w,
    int R, int E,
    const int* __restrict__ eoff,
    int* __restrict__ cursor,
    int* __restrict__ sorted_tok,
    float* __restrict__ route_w,
    int* __restrict__ inv_pos)        // [R] 逆映射：r -> sorted 位置 p
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    int e = eidx[r];
    if (e < 0 || e >= E) return;
    // cursor 是专家内局部偏移，需加 eoff[e] 转成全局 sorted 位置
    int local = atomicAdd(&cursor[e], 1);
    int p = eoff[e] + local;
    sorted_tok[p] = r;
    route_w[p] = topk_w[r];
    inv_pos[r] = p;
}

// ---------------------------------------------------------------------------
// 4. GEMM1 + SwiGLU：act[p,i] = silu(sum_h X[t,h]*W12[e,i,h]) * sum_h X[t,h]*W12[e,I+i,h]
//    p 属于专家 e（由 eoff 二分定位），t = sorted_tok[p]/K
// ---------------------------------------------------------------------------
__global__ void moe_gemm1_swiglu_kernel(
    const uint16_t* __restrict__ X,       // [T,H] bf16
    const int* __restrict__ sorted_tok,   // [R]
    const int* __restrict__ eoff,         // [E+1]
    int E, int R, int H, int I, int K,
    const uint16_t* __restrict__ W12,     // [E,2I,H] bf16
    uint16_t* __restrict__ Act)           // [R,I] bf16
{
    int p = blockIdx.x;
    if (p >= R) return;

    int lo = 0, hi = E;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (eoff[mid + 1] <= p) lo = mid + 1; else hi = mid;
    }
    int e = lo;
    if (e >= E || eoff[e] == eoff[e + 1]) return;

    int r = sorted_tok[p];
    int t = r / K;
    const uint16_t* xrow = X + (size_t)t * H;
    const uint16_t* wg = W12 + (size_t)e * 2 * I * H;
    const uint16_t* wu = wg + (size_t)I * H;

    for (int col = threadIdx.x; col < I; col += blockDim.x) {
        float g = 0.0f, u = 0.0f;
        for (int kk = 0; kk < H; ++kk) {
            float xf = bf2f(xrow[kk]);
            g += xf * bf2f(wg[(size_t)col * H + kk]);
            u += xf * bf2f(wu[(size_t)col * H + kk]);
        }
        Act[(size_t)p * I + col] = f2bf(g / (1.0f + expf(-g)) * u);
    }
}

// ---------------------------------------------------------------------------
// 5. GEMM2：Rout[p,h] = sum_i Act[p,i] * Wout[e,h,i]（fp32 累加）
// ---------------------------------------------------------------------------
__global__ void moe_gemm2_kernel(
    const uint16_t* __restrict__ Act,     // [R,I] bf16
    const int* __restrict__ eoff,
    int E, int R, int H, int I,
    const uint16_t* __restrict__ Wout,    // [E,H,I] bf16
    float* __restrict__ Rout)             // [R,H] fp32
{
    int p = blockIdx.x;
    if (p >= R) return;

    int lo = 0, hi = E;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (eoff[mid + 1] <= p) lo = mid + 1; else hi = mid;
    }
    int e = lo;
    if (e >= E || eoff[e] == eoff[e + 1]) return;

    const uint16_t* arow = Act + (size_t)p * I;
    const uint16_t* w = Wout + (size_t)e * H * I;

    // 每个线程固定负责一个输出列（col = blockIdx.y*BLOCK + threadIdx.x）
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= H) return;
    float acc = 0.0f;
    for (int kk = 0; kk < I; ++kk) {
        acc += bf2f(arow[kk]) * bf2f(w[(size_t)col * I + kk]);
    }
    Rout[(size_t)p * H + col] = acc;
}

// ---------------------------------------------------------------------------
// 6. combine：按路由权重把 sorted 行合并回 T 行
//    Rout 已按 sorted 顺序；route_w[p] 与 sorted_tok[p] 配套
// ---------------------------------------------------------------------------
__global__ void moe_combine_kernel(
    const float* __restrict__ Rout,       // [R,H]
    const int* __restrict__ sorted_tok,   // [R] -> r
    const float* __restrict__ route_w,    // [R]
    const int* __restrict__ inv_pos,      // [R] r -> sorted 位置
    int R, int K, int T, int H,
    uint16_t* __restrict__ Out)           // [T,H] bf16
{
    int t = blockIdx.x;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float acc = 0.0f;
        // 逆映射：r = t*K+k，p = inv_pos[r]，O(K)
        for (int k = 0; k < K; ++k) {
            int r = t * K + k;
            if (r < R) {
                int p = inv_pos[r];
                acc += Rout[(size_t)p * H + h] * route_w[p];
            }
        }
        Out[(size_t)t * H + h] = f2bf(acc);
    }
}
