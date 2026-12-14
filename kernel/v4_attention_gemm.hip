// v4_attention_gemm.hip — 阶段 3：MLA decode attention 的 GEMM 化版本
// 结合律重排：score[h][t] = q_aug[h]·K_aug[t]（[64,576]×[576,seq] GEMM）
//            out[h][d]  = Σ_t p[h][t] × V[t][d]（[64,seq]×[seq,512] GEMM）
// 三 kernel：score_gemm → softmax_sink（含 sliding 窗口）→ out_gemm
// 对比朴素版（mla_attn_decode，0.325 ms/层 @seq1024）
//
// 编译: /opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -o test_v4attn_gemm test_v4_attention_gemm.hip

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <algorithm>

#define CK(x) do { hipError_t e_=(x); if(e_!=hipSuccess){ \
  printf("HIP ERR %s@%d: %s\n",#x,__LINE__,hipGetErrorString(e_)); exit(1);} } while(0)

typedef __hip_bfloat16 bf16;
__device__ __forceinline__ float bf2f(uint16_t v) {
    return __uint_as_float((uint32_t)v << 16);
}

// ---------- kernel 1: score GEMM（q_aug [H,576] × K_aug^T [576,seq]） ----------
// 布局: q_aug [H,576] bf16 行主；K_aug [seq,576] bf16 行主；scores [H,seq] f32
// grid=(seq/256, H)，block=256（每线程 1 输出，K 循环 uint4 向量化）
__global__ void attn_score_gemm(
    const uint16_t* __restrict__ qa,   // [H,576]
    const uint16_t* __restrict__ ka,   // [seq,576]
    float* __restrict__ scores,        // [H,seq]
    int H, int seq, int D2)            // D2=576
{
    int h = blockIdx.y;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H || t >= seq) return;

    const uint16_t* qa_row = qa + (size_t)h * D2;
    const uint16_t* ka_row = ka + (size_t)t * D2;
    float acc = 0.f;
    int k = 0;
    for (; k + 8 <= D2; k += 8) {
        const uint4* a4 = reinterpret_cast<const uint4*>(qa_row + k);
        const uint4* b4 = reinterpret_cast<const uint4*>(ka_row + k);
        uint4 xa = *a4, xb = *b4;
        acc += bf2f(xa.x & 0xFFFF) * bf2f(xb.x & 0xFFFF)
             + bf2f(xa.x >> 16)     * bf2f(xb.x >> 16)
             + bf2f(xa.y & 0xFFFF) * bf2f(xb.y & 0xFFFF)
             + bf2f(xa.y >> 16)     * bf2f(xb.y >> 16)
             + bf2f(xa.z & 0xFFFF) * bf2f(xb.z & 0xFFFF)
             + bf2f(xa.z >> 16)     * bf2f(xb.z >> 16)
             + bf2f(xa.w & 0xFFFF) * bf2f(xb.w & 0xFFFF)
             + bf2f(xa.w >> 16)     * bf2f(xb.w >> 16);
    }
    for (; k < D2; ++k) acc += bf2f(qa_row[k]) * bf2f(ka_row[k]);
    scores[(size_t)h * seq + t] = acc;
}

// ---------- kernel 2: softmax + sink（每 head 一个 block，窗口内归一） ----------
// grid=(H,)，block=1024（每线程多 token，shared 归约）
// sliding: 只处理 [win_start, seq)；sink 作为额外归一项
__global__ void attn_softmax_sink(
    float* __restrict__ scores,        // [H,seq]（输入 score，输出归一化 p）
    const float* __restrict__ sink,    // [H]
    int H, int seq, int win_start)
{
    int h = blockIdx.x;
    __shared__ float s_red[32];
    int tid = threadIdx.x;
    float* row = scores + (size_t)h * seq;
    int L = seq - win_start;
    float* roww = row + win_start;

    // max
    float lmax = -1e30f;
    for (int t = tid; t < L; t += blockDim.x) lmax = fmaxf(lmax, roww[t]);
    // block 归约（warp + shared）
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    if ((tid & 31) == 0) s_red[tid / 32] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = s_red[0];
        for (int w = 1; w < (blockDim.x + 31) / 32; ++w) m = fmaxf(m, s_red[w]);
        s_red[0] = fmaxf(m, sink[h]);
    }
    __syncthreads();
    float mx = s_red[0];

    // sum
    float lsum = 0.f;
    for (int t = tid; t < L; t += blockDim.x) {
        float p = expf(roww[t] - mx);
        roww[t] = p;
        lsum += p;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    if ((tid & 31) == 0) s_red[tid / 32] = lsum;
    __syncthreads();
    if (tid == 0) {
        float s = s_red[0];
        for (int w = 1; w < (blockDim.x + 31) / 32; ++w) s += s_red[w];
        s += expf(sink[h] - mx);           // sink 项
        s_red[0] = s;
    }
    __syncthreads();
    float gsum = s_red[0];

    // 归一
    for (int t = tid; t < L; t += blockDim.x) roww[t] /= gsum;
}

// ---------- kernel 3: out GEMM（p [H,seq] × V [seq,512]） ----------
// grid=(512/256, H)，block=256；每线程 1 输出，K=win_len 循环
__global__ void attn_out_gemm(
    const float* __restrict__ p,       // [H,seq]（窗口内 p 从 win_start 起）
    const uint16_t* __restrict__ V,    // [seq,512] bf16
    float* __restrict__ out,           // [H,512]
    int H, int seq, int D, int win_start)
{
    int h = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H || d >= D) return;

    const float* prow = p + (size_t)h * seq;
    float acc = 0.f;
    for (int t = win_start; t < seq; ++t)
        acc += prow[t] * bf2f(V[(size_t)t * D + d]);
    out[(size_t)h * D + d] = acc;
}

// ================= 测试 =================
static float bf2fh(unsigned short v) {
    unsigned int ui = ((unsigned int)v) << 16;
    float f; __builtin_memcpy(&f, &ui, 4); return f;
}
static unsigned short f2bh(float f){ unsigned int u; __builtin_memcpy(&u, &f, 4); unsigned int r = (u + 0x7fffu + ((u>>16)&1u)) >> 16; return (unsigned short)r; }

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    int seq = argc > 2 ? atoi(argv[2]) : 1024;
    CK(hipSetDevice(dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    const int H = 64, D = 512, D2 = 576;
    int win_start = seq > 128 ? seq - 128 : 0;
    printf("GEMM 化 MLA decode attention: H=%d D=%d seq=%d win=%d\n", H, D, seq, seq - win_start);

    // 数据（bf16）
    unsigned short *dqa, *dka, *dV, *dAct_ref;
    float *dscores, *dsink, *dout_g, *dout_ref, *dscratch;
    CK(hipMalloc(&dqa, (size_t)H*D2*2)); CK(hipMalloc(&dka, (size_t)seq*D2*2));
    CK(hipMalloc(&dV, (size_t)seq*D*2)); CK(hipMalloc(&dAct_ref, (size_t)seq*D*2));
    CK(hipMalloc(&dscores, (size_t)H*seq*4)); CK(hipMalloc(&dsink, H*4));
    CK(hipMalloc(&dout_g, (size_t)H*D*4)); CK(hipMalloc(&dout_ref, (size_t)H*D*4));
    CK(hipMalloc(&dscratch, (size_t)H*seq*4));
    float hsink[H];
    for (int i = 0; i < H*D2; ++i) dqa[i] = f2bh(0.3f*((int)(i%37)-18)/18.0f);
    for (size_t i = 0; i < (size_t)seq*D2; ++i) dka[i] = f2bh(0.3f*((int)(i%41)-20)/20.0f);
    for (size_t i = 0; i < (size_t)seq*D; ++i) dV[i] = f2bh(0.3f*((int)(i%53)-26)/26.0f);
    for (int i = 0; i < (size_t)seq*D; ++i) dAct_ref[i] = f2bh(0.3f*((int)(i%61)-30)/30.0f);
    for (int h = 0; h < H; ++h) hsink[h] = 0.05f*(h%7);
    CK(hipMemcpy(dsink, hsink, H*4, hipMemcpyHostToDevice));

    // ---- 对照：朴素版 mla_attn_decode（来自 v4_attention.hip）----
    // 为对照直接内联朴素 kernel 逻辑（用同一数据构造 q/K/V 的 bf16）
    extern void mla_ref_dummy();  // 占位（朴素版对照用 CPU）
    // CPU 参考（对 GEMM 化三 kernel 的完整数学）
    float* hqa = (float*)malloc(H*D2*4); float* hka = (float*)malloc((size_t)seq*D2*4);
    float* hV = (float*)malloc((size_t)seq*D*4); float* hAct = (float*)malloc((size_t)seq*D*4);
    float* hsinkf = (float*)malloc(H*4);
    for (int i = 0; i < H*D2; ++i) hqa[i] = bf2fh(dqa[i]);
    for (size_t i = 0; i < (size_t)seq*D2; ++i) hka[i] = bf2fh(dka[i]);
    for (size_t i = 0; i < (size_t)seq*D; ++i) { hV[i] = bf2fh(dV[i]); hAct[i] = bf2fh(dAct_ref[i]); }
    for (int h = 0; h < H; ++h) hsinkf[h] = hsink[h];
    float* href = (float*)malloc((size_t)H*D*4);
    for (int h = 0; h < H; ++h) {
        float mx = -1e30f;
        float* sc = (float*)malloc(seq*4);
        for (int t = win_start; t < seq; ++t) {
            float s = 0; for (int k = 0; k < D2; ++k) s += hqa[h*D2+k] * hka[(size_t)t*D2+k];
            sc[t] = s; mx = fmaxf(mx, s);
        }
        mx = fmaxf(mx, hsinkf[h]);
        float sum = expf(hsinkf[h] - mx);
        for (int t = win_start; t < seq; ++t) sum += expf(sc[t] - mx);
        for (int d = 0; d < D; ++d) {
            float o = 0;
            for (int t = win_start; t < seq; ++t) o += (expf(sc[t]-mx)/sum) * hV[(size_t)t*D+d];
            href[h*D+d] = o;
        }
        free(sc);
    }

    // ---- GPU 三 kernel ----
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    dim3 g1((seq + 255)/256, H);
    attn_score_gemm<<<g1, 256>>>(dqa, dka, dscores, H, seq, D2);
    CK(hipDeviceSynchronize());
    attn_softmax_sink<<<dim3(H), 256>>>(dscores, dsink, H, seq, win_start);
    CK(hipDeviceSynchronize());
    // softmax 后 p 在 dscores 的窗口区；朴素版对照需要同一数据——此处直接 GEMM2
    attn_out_gemm<<<dim3(D/256, H), 256>>>(dscores, dV, dout_g, H, seq, D, win_start);
    CK(hipDeviceSynchronize());

    float* houtg = (float*)malloc(H*D*4);
    CK(hipMemcpy(houtg, dout_g, H*D*4, hipMemcpyDeviceToHost));
    double mae = 0, mx = 0;
    for (size_t i = 0; i < (size_t)H*D; ++i) {
        mae += fabs(houtg[i] - href[i]);
        mx = fmax(mx, fabs(href[i]));
    }
    printf("[正确性] GEMM化 vs CPU fp32: MAE=%.3e 相对=%.2e\n", mae/(H*D), mae/(H*D)/mx);

    // ---- 计时（重复 20 次）----
    auto s0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 20; ++i) {
        attn_score_gemm<<<g1, 256>>>(dqa, dka, dscores, H, seq, D2);
        attn_softmax_sink<<<dim3(H), 256>>>(dscores, dsink, H, seq, win_start);
        attn_out_gemm<<<dim3(D/256, H), 256>>>(dscores, dV, dout_g, H, seq, D, win_start);
    }
    CK(hipDeviceSynchronize());
    auto s1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double>(s1 - s0).count() * 1000 / 20;
    printf("[性能] GEMM化 attention: %.3f ms/层（朴素版 0.325 ms 对照）→ 43 层 %.1f ms/token\n",
           ms, ms * 43);
    printf("V4_ATTN_GEMM_DONE\n");
    return 0;
}
