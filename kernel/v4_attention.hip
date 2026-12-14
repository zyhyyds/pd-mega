// v4_attention.hip — 阶段 3：V4-Flash MLA decode attention kernel
// 架构参数（实测 config）：64 heads、单 KV 头、head_dim 512、qk_rope 64、sliding_window 128
// KV cache（transformers 实测布局）：cache_k [seq,512]、cache_v [seq,512] bf16；rope 分量独立 [seq,64]
// 设计：每 head 一个 warp（64 heads = 16 blocks × 256 线程 × 4 warp），warp 级独立无 block 同步
//   pass1: score[t] = q_h·K[t] + q_rope_h·k_rope[t]（lane 分段 8 维 dot + shuffle 归约，存 scratch）
//   pass2: softmax(+sink) → V 加权累加（lane 分段 8 维）
// fp32 计算；sliding_window 由调用方传 win_start
//
// 编译: /opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -o test_v4attn test_v4_attention.hip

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
static float bf2f_dev_host(unsigned short v) {
    unsigned int ui = ((unsigned int)v) << 16;
    float f; __builtin_memcpy(&f, &ui, 4); return f;
}
__device__ __forceinline__ float bf2f(uint16_t v) {
    return __uint_as_float((uint32_t)v << 16);
}
__device__ __forceinline__ float warp_reduce(float v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1)
        v += __shfl_xor(v, off, 64);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off, 64));
    return v;
}

// grid = (H/4,)，block = 256（4 warp，每 warp 1 head）；scratch [H, seq]
__global__ void mla_attn_decode(
    const uint16_t* __restrict__ q,        // [H, D] bf16
    const uint16_t* __restrict__ q_rope,   // [H, 64] bf16
    const uint16_t* __restrict__ cache_k,  // [seq, D] bf16
    const uint16_t* __restrict__ cache_v,  // [seq, D] bf16
    const uint16_t* __restrict__ k_rope,   // [seq, 64] bf16
    const float* __restrict__ sink,        // [H] f32
    float* __restrict__ scratch,           // [H, seq] f32
    float* __restrict__ out,               // [H, D] f32
    int H, int D, int R, int seq, int win_start, int dbg_stage)
{
    int head = blockIdx.x * 4 + (threadIdx.x / 64);
    int lane = threadIdx.x % 64;
    if (head >= H) return;

    int t_start = win_start;
    int L = seq - t_start;
    float* sc = scratch + (size_t)head * seq;

    // 每 lane 的维度段（D=512 → 8 维/lane；rope 64 → 1 维/lane）
    const int VSEG = D / 64;               // 8
    float qv[8];
    for (int j = 0; j < VSEG; ++j) qv[j] = bf2f(q[(size_t)head * D + lane * VSEG + j]);
    float qr = bf2f(q_rope[(size_t)head * 64 + lane]);

    // ---- pass1: score——token 全遍历（所有 lane 同 token），维度 lane 分段，per-token 归约 ----
    for (int t = 0; t < L; ++t) {
        const uint16_t* kt = cache_k + (size_t)(t_start + t) * D + lane * VSEG;
        float s = 0.f;
        for (int j = 0; j < VSEG; ++j) s += qv[j] * bf2f(kt[j]);
        s += qr * bf2f(k_rope[(size_t)(t_start + t) * 64 + lane]);
        s = warp_reduce(s);                 // 跨 lane = 完整 (512+64) 维 dot
        if (lane == 0) sc[t] = s;
    }
    if (dbg_stage == 1) {                  // 只输出 score
        if (lane == 0 && head == 0)
            for (int t = 0; t < L; ++t) out[t] = sc[t];
        return;
    }

    // ---- softmax(+sink)：warp 内每 lane 段 max/sum，sink 参与 sum ----
    // lane 段: [lseg0, lseg1)
    // softmax: 跨步模式（与 pass1 写入一致），sink 参与归一
    int lane0_dbg = 0;
    float lmax = -1e30f;
    for (int t = lane; t < L; t += 64) lmax = fmaxf(lmax, sc[t]);
    float gmax = warp_max(lmax);
    float gmax_sink = fmaxf(gmax, sink[head]);
    float lsum = 0.f;
    for (int t = lane; t < L; t += 64) {
        float p = expf(sc[t] - gmax_sink);
        sc[t] = p;                          // 复用 scratch 存未归一 p
        lsum += p;
    }
    float p_sink = expf(sink[head] - gmax_sink);
    float gsum = warp_reduce(lsum) + p_sink;
    if (dbg_stage == 2) {                  // 输出 softmax 归一后 p
        if (lane == 0 && head == 0) {
            for (int t = lane0_dbg; t < L; t += 64) {}
            for (int t = 0; t < L; ++t) out[t] = sc[t] / gsum;
            out[L] = gsum; out[L+1] = p_sink;
        }
        return;
    }

    // ---- pass2: V 加权——token 全遍历（所有 lane 同步循环），维度 lane 分段（无需归约） ----
    // 每 lane 负责维度段 [lane*8, lane*8+8)，累加全部 token 的加权贡献
    float acc[8];
    for (int j = 0; j < VSEG; ++j) acc[j] = 0.f;
    for (int t = 0; t < L; ++t) {
        float p = sc[t] / gsum;
        const uint16_t* vt = cache_v + (size_t)(t_start + t) * D + lane * VSEG;
        for (int j = 0; j < VSEG; ++j) acc[j] += p * bf2f(vt[j]);
    }
    for (int j = 0; j < VSEG; ++j)
        out[(size_t)head * D + lane * VSEG + j] = acc[j];
}

// ================= CPU 参考（fp64） =================
static void cpu_ref(const double* q, const double* q_rope,
                    const double* ck, const double* cv, const double* kr,
                    const double* sink, double* out,
                    int H, int D, int R, int seq, int win_start) {
    int t_start = win_start, L = seq - t_start;
    for (int h = 0; h < H; ++h) {
        double* sc = new double[L];
        for (int i = 0; i < L; ++i) {
            double s = 0;
            for (int j = 0; j < D; ++j) s += q[h*D+j] * ck[(size_t)(t_start+i)*D + j];
            for (int l = 0; l < 64; ++l) s += q_rope[h*64+l] * kr[(size_t)(t_start+i)*64+l];
            sc[i] = s;
        }
        double mx = sink[h];
        for (int i = 0; i < L; ++i) mx = std::max(mx, sc[i]);
        double sum = exp(sink[h] - mx);
        for (int i = 0; i < L; ++i) sum += exp(sc[i] - mx);
        for (int j = 0; j < D; ++j) out[h*D+j] = 0;
        for (int i = 0; i < L; ++i) {
            double p = exp(sc[i] - mx) / sum;
            for (int j = 0; j < D; ++j) out[h*D+j] += p * cv[(size_t)(t_start+i)*D + j];
        }
        delete[] sc;
    }
}

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(hipSetDevice(dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    printf("设备: %s CU=%d\n", prop.name, prop.multiProcessorCount);

    const int H = 64, D = 512, R = 64;
    int seq = argc > 2 ? atoi(argv[2]) : 1024;
    printf("MLA decode attention: H=%d D=%d seq=%d\n", H, D, seq);

    int dbg_stage = argc > 4 ? atoi(argv[4]) : 0;
    if (dbg_stage == 1) { printf("dbg: 只跑 pass1 score（head0）\n"); }
    if (dbg_stage == 2) { printf("dbg: 跑到 softmax\n"); }
    // CPU score 参考（head0, dbg 用）
    // 合成数据（fp64 主控，转 bf16 下发）
    double *hq = new double[H*D], *hqr = new double[H*64];
    double *hck = new double[(size_t)seq*D], *hcv = new double[(size_t)seq*D], *hkr = new double[seq*64];
    double hsink[H];
    int ones_mode = argc > 3 ? atoi(argv[3]) : 0;
    srand(12345);
    auto rnd = [ones_mode](){ return ones_mode ? 1.0 : (rand()/(double)RAND_MAX - 0.5) * 1.0; };
    for (int i = 0; i < H*D; ++i) hq[i] = rnd();
    for (int i = 0; i < H*64; ++i) hqr[i] = rnd();
    for (size_t i = 0; i < (size_t)seq*D; ++i) hck[i] = rnd();
    for (size_t i = 0; i < (size_t)seq*D; ++i) hcv[i] = rnd();
    for (int i = 0; i < seq*64; ++i) hkr[i] = rnd();
    for (int h = 0; h < H; ++h) hsink[h] = ones_mode ? 0.0 : rnd() * 0.5;

    // bf16 下发（CPU 参考同步使用 bf16 解码值，隔离 kernel 误差）
    unsigned short *dq, *dqr, *dck, *dcv, *dkr;
    float *dsink, *dscratch, *dout;
    CK(hipMalloc(&dq, (size_t)H*D*2)); CK(hipMalloc(&dqr, H*64*2));
    CK(hipMalloc(&dck, (size_t)seq*D*2)); CK(hipMalloc(&dcv, (size_t)seq*D*2)); CK(hipMalloc(&dkr, seq*64*2));
    CK(hipMalloc(&dsink, H*4)); CK(hipMalloc(&dscratch, (size_t)H*seq*4)); CK(hipMalloc(&dout, (size_t)H*D*4));
    auto h2b = [](double v){ float fv = (float)v; unsigned int u; __builtin_memcpy(&u, &fv, 4); unsigned int r = (u + 0x7fffu + ((u>>16)&1u)) >> 16; return (unsigned short)r; };
    for (int i = 0; i < H*D; ++i) { dq[i] = h2b(hq[i]); hq[i] = bf2f_dev_host(dq[i]); }
    for (int i = 0; i < H*64; ++i) { dqr[i] = h2b(hqr[i]); hqr[i] = bf2f_dev_host(dqr[i]); }
    for (size_t i = 0; i < (size_t)seq*D; ++i) {
        dck[i] = h2b(hck[i]); dcv[i] = h2b(hcv[i]);
        hck[i] = bf2f_dev_host(dck[i]); hcv[i] = bf2f_dev_host(dcv[i]);
    }
    for (int i = 0; i < seq*64; ++i) { dkr[i] = h2b(hkr[i]); hkr[i] = bf2f_dev_host(dkr[i]); }
    {
        float hs[H]; for (int h = 0; h < H; ++h) hs[h] = (float)hsink[h];
        CK(hipMemcpy(dsink, hs, H*4, hipMemcpyHostToDevice));
    }
    // 两个 window 场景: 全量 + sliding 128
    int win_starts[2] = {0, seq - (seq > 128 ? 128 : seq)};
    for (int sc_i = 0; sc_i < 2; ++sc_i) {
        int ws = win_starts[sc_i];
        CK(hipMemset(dout, 0, (size_t)H*D*4));
        auto s = std::chrono::high_resolution_clock::now();
        mla_attn_decode<<<dim3(H/4), dim3(256)>>>(dq, dqr, dck, dcv, dkr, dsink, dscratch, dout, H, D, R, seq, ws, dbg_stage);
        CK(hipDeviceSynchronize());
        auto en = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double>(en - s).count() * 1000;
        float* hout = (float*)malloc((size_t)H*D*4);
        CK(hipMemcpy(hout, dout, (size_t)H*D*4, hipMemcpyDeviceToHost));
        // CPU 参考
        double* rout = new double[H*D];
        cpu_ref(hq, hqr, hck, hcv, hkr, hsink, rout, H, D, R, seq, ws);
        if (ones_mode && sc_i == 1) {
            printf("  GPU head0 out 前8: ");
            for (int j = 0; j < 8; ++j) printf("%.4f ", hout[j]);
            printf("\n  GPU head0 out 中段: ");
            for (int j = 200; j < 204; ++j) printf("%.4f ", hout[j]);
            printf("\n");
        }
        if (dbg_stage >= 1 && sc_i == 0) {
            printf("  dbg head0 score 前8（GPU）: "); 
            for (int t = 0; t < 8; ++t) printf("%.3f ", hout[t]);
            printf("\n  dbg head0 score 前8（CPU）: ");
            for (int t = 0; t < 8; ++t) {
                double s = 0;
                for (int j = 0; j < D; ++j) s += hq[j] * hck[j];
                for (int l = 0; l < 64; ++l) s += hqr[l] * hkr[l];
                printf("%.3f ", s);
            }
            printf("\n");
        }
        double mae = 0, mx = 0;
        for (size_t i = 0; i < (size_t)H*D; ++i) {
            mae += fabs(hout[i] - rout[i]);
            mx = std::max(mx, fabs(rout[i]));
        }
        // nan 定位（位检查：-O3 fast-math 下 std::isnan 不可靠）
        auto is_nan_bits = [](float f) { unsigned u; __builtin_memcpy(&u, &f, 4); return (u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu) != 0; };
        auto is_nan_bits_d = [](double f) { unsigned long long u; __builtin_memcpy(&u, &f, 8); return (u & 0x7FF0000000000000ull) == 0x7FF0000000000000ull && (u & 0xFFFFFFFFFFFFFull) != 0; };
        int gpu_nan = -1, cpu_nan = -1;
        for (size_t i = 0; i < (size_t)H*D; ++i) {
            if (is_nan_bits(hout[i]) && gpu_nan < 0) gpu_nan = (int)i;
            if (is_nan_bits_d(rout[i]) && cpu_nan < 0) cpu_nan = (int)i;
        }
        if (gpu_nan >= 0) printf("  GPU nan @ h=%d d=%d | ", gpu_nan / D, gpu_nan % D);
        if (cpu_nan >= 0) printf("CPU nan @ h=%d d=%d | ", cpu_nan / D, cpu_nan % D);
        if (gpu_nan < 0 && cpu_nan < 0) printf("  无nan但MAE=nan | ");
        printf("[%s window=%d] 耗时=%.2f ms | MAE=%.2e | 输出幅值=%.2f\n",
               sc_i == 0 ? "全量" : "sliding", seq - ws, ms, mae/(H*D), mx);
        free(hout); delete[] rout;
    }
    // 吞吐测量（重复 20 次）
    {
        auto s = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 20; ++i)
            mla_attn_decode<<<dim3(H/4), dim3(256)>>>(dq, dqr, dck, dcv, dkr, dsink, dscratch, dout, H, D, R, seq, seq - 128, 0);
        CK(hipDeviceSynchronize());
        auto en = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double>(en - s).count() * 1000 / 20;
        printf("[吞吐] sliding window decode attention: %.3f ms/token（43 层外推 %.1f ms/token，占预算 %.0f%%）\n",
               ms, ms * 43, ms * 43 / 17.5 * 100);
    }
    printf("V4_ATTN_DONE\n");
    return 0;
}
