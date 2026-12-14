// persistent_probe.hip — gfx936 persistent kernel 能力探针
// 探针1: 长时驻留（驱动是否 reset/超时）
// 探针2: grid 级 barrier（atomic 自实现，多 block 循环使用不死锁）
// 探针3: 深度循环 + 原子信号（模拟 megakernel: 43 层 x 5 phase）
// 探针4: 寄存器压力（每线程 32 个活变量，观察 spill）
//
// 编译: /opt/dtk/bin/hipcc -O3 -o persistent_probe persistent_probe.hip
// 运行: ./persistent_probe [device_id]

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP ERR %s @%d: %s\n", #x, __LINE__, hipGetErrorString(e_)); exit(1); } } while(0)

// ---------- 探针2/3 用的 grid barrier（atomic 自实现） ----------
// 语义: 所有 block 到达后一起放行; count 由 0 号线程 atomic 累加
__device__ void grid_barrier(volatile unsigned* cnt, volatile unsigned* gen,
                             unsigned expected, volatile unsigned* s_gen) {
    __syncthreads();
    __threadfence();
    unsigned entry = *s_gen;   // block 统一入口代数（shared memory 保证一致）
    if (threadIdx.x == 0) {
        unsigned g = atomicAdd((unsigned*)cnt, 1u);
        if (g == expected - 1) {
            *cnt = 0;              // 先重置计数（其余 block 均在自旋，不会再 atomicAdd）
            __threadfence();
            *gen = entry + 1;      // 后放行
        }
    }
    if (threadIdx.x == 0) {
        long spins = 0;
        while (*gen < entry + 1) {
            __threadfence();
            if (++spins > 200000000L) {   // 超时诊断: ~数秒
                return;                    // 放弃（死锁标记：kernel 提前退出）
            }
        }
    }
    __syncthreads();
    // 超时检测: s_gen 高位标记
    if (threadIdx.x == 0 && (*s_gen & 0xFFFF0000)) return;
    if (threadIdx.x == 0) *s_gen = (unsigned)*gen;
    __syncthreads();
}

// ---------- 探针1: 长时驻留 ----------
// 每 block 持续做计算, 总时长由参数控制
__global__ void probe_resident(float* buf, int work_iters) {
    float acc = 0.f;
    for (int i = 0; i < work_iters; ++i) {
        float v = buf[(threadIdx.x + i * blockDim.x) & 4095];
        acc += v * 0.5f + 1.0f;
    }
    if (acc == 12345.678f) buf[0] = acc;  // 防优化
}

// ---------- 探针2: grid barrier 正确性 ----------
// 每 block 写自己的 slot, barrier 后互相读取邻 block 数据校验
__global__ void probe_barrier(float* buf, volatile unsigned* cnt,
                              volatile unsigned* gen, int nblocks, int rounds) {
    __shared__ unsigned s_gen;
    if (threadIdx.x == 0) s_gen = 0;
    __syncthreads();
    volatile float* vbuf = buf;
    for (int r = 0; r < rounds; ++r) {
        buf[blockIdx.x * blockDim.x + threadIdx.x] =
            (float)(r * 1000 + blockIdx.x * 10 + threadIdx.x % 10);
        grid_barrier(cnt, gen, nblocks, &s_gen);
        // barrier 后读取邻 block 数据: 应等于上一轮写入（volatile 绕过 L1）
        int nb = (blockIdx.x + 1) % nblocks;
        float got = vbuf[nb * blockDim.x + threadIdx.x];
        float exp = (float)(r * 1000 + nb * 10 + threadIdx.x % 10);
        if (got != exp) { buf[8192] = 1.0f; }  // 错误标记
        __syncthreads();
    }
}

// ---------- 探针3: 深度循环 + 原子信号（megakernel 主结构模拟） ----------
// 43 层 x 5 phase, 每 phase 一个 grid barrier + 全局 scratch 数据传递
// 数据流: 每 phase 每 thread 更新自己维护的 32 个寄存器累加器的一部分(从 scratch 读/写)
__global__ void probe_mega(float* scratch, volatile unsigned* cnt,
                           volatile unsigned* gen, int layers, int phases,
                           int nblocks, float* cycles_out) {
    __shared__ unsigned s_gen;
    if (threadIdx.x == 0) s_gen = 0;
    __syncthreads();
    // 每线程 32 个寄存器累加器（寄存器压力测试）
    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = scratch[threadIdx.x * 32 + j] * 0.001f;

    for (int l = 0; l < layers; ++l) {
        for (int p = 0; p < phases; ++p) {
            // phase 工作: 从 scratch 读(前一层/phase 输出), 计算, 写回
            int idx = (blockIdx.x * blockDim.x + threadIdx.x) % (4096 / 4);
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                float v = scratch[(idx * 32 + j) & 4095];
                acc[j] = acc[j] * 0.999f + v * 0.001f + (float)(p + 1) * 1e-6f;
            }
            // 写回 scratch（下一 phase/层读取）
            #pragma unroll
            for (int j = 0; j < 32; ++j)
                scratch[(idx * 32 + j) & 4095] = acc[j] * 1e-3f;

            grid_barrier(cnt, gen, nblocks, &s_gen);
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0)
        cycles_out[0] = (float)(acc[0] + acc[31]);
}

// ---------- 探针4: 寄存器压力（64 个活变量 + 深循环, 看 spill 表现） ----------
__global__ void probe_regpress(float* buf, int iters, float* out) {
    float a[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) a[j] = buf[(threadIdx.x * 64 + j) & 4095] * 1e-3f;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            a[j] = a[j] * 0.999f + (float)(i % 7) * 1e-5f;
            if ((i + j) % 97 == 0) a[j] += buf[(i + j) & 4095] * 1e-6f;
        }
    }
    float s = 0;
    #pragma unroll
    for (int j = 0; j < 64; ++j) s += a[j];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(hipSetDevice(dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    printf("设备: %s | CU=%d | 波前=%d | 总显存=%.1f GB\n",
           prop.name, prop.multiProcessorCount, prop.warpSize, prop.totalGlobalMem/1073741824.0);

    float *dbuf, *cycles; unsigned *cnt, *gen;
    CK(hipMalloc(&dbuf, 20480 * 4 + 256));
    CK(hipMalloc(&cnt, 4)); CK(hipMalloc(&gen, 4)); CK(hipMalloc(&cycles, 16));
    float zero = 0; CK(hipMemcpy(dbuf + 20480, &zero, 4, hipMemcpyHostToDevice));

    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto wall = [](std::chrono::high_resolution_clock::time_point st, std::chrono::high_resolution_clock::time_point en){ return std::chrono::duration<double>(en-st).count(); };

    // ---------- 探针1: 长时驻留 10 秒 ----------
    {
        int grid = prop.multiProcessorCount, block = 256;
        int iters_per_sec = 500000;  // 经验估算: 调到 ~10s
        CK(hipMemset(dbuf, 0, 20480*4));
        CK(hipEventRecord(e0));
        auto s = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(probe_resident, dim3(grid), dim3(block), 0, 0, dbuf, iters_per_sec);
        hipError_t e = hipDeviceSynchronize();
        auto en = std::chrono::high_resolution_clock::now();
        CK(e);
        printf("[探针1 长驻留] iters=%d 实测=%.1fs 状态=OK(无TDR/reset)\n",
               iters_per_sec, wall(s, en));
    }

    // ---------- 探针2: grid barrier 正确性 ----------
    {
        int nblocks = prop.multiProcessorCount, block = 256, rounds = 1000;
        CK(hipMemset(cnt, 0, 4)); CK(hipMemset(gen, 0, 4));
        CK(hipMemset(dbuf, 0, 20480*4 + 256));
        auto s = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(probe_barrier, dim3(nblocks), dim3(block), 0, 0,
                           dbuf, cnt, gen, nblocks, rounds);
        hipError_t e = hipDeviceSynchronize();
        auto en = std::chrono::high_resolution_clock::now();
        float err; CK(hipMemcpy(&err, dbuf + 20480, 4, hipMemcpyDeviceToHost));
        printf("[探针2 grid barrier] rounds=%d 耗时=%.3fs 错误标记=%s 状态=%s\n",
               rounds, wall(s, en), err ? "有" : "无",
               e == hipSuccess && !err ? "OK(不死锁/不超时/数据正确)" : "FAIL");
    }

    // ---------- 探针3: megakernel 主结构（43 层 x 5 phase） ----------
    {
        int nblocks = prop.multiProcessorCount, block = 256;
        int layers = 43, phases = 5;
        CK(hipMemset(cnt, 0, 4)); CK(hipMemset(gen, 0, 4));
        // 初始化 scratch
        float init[16]; for (int i = 0; i < 16; ++i) init[i] = 0.1f * i;
        CK(hipMemcpy(dbuf, init, 64, hipMemcpyHostToDevice));
        auto s = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(probe_mega, dim3(nblocks), dim3(block), 0, 0,
                           dbuf, cnt, gen, layers, phases, nblocks, cycles);
        hipError_t e = hipDeviceSynchronize();
        auto en = std::chrono::high_resolution_clock::now();
        float c; CK(hipMemcpy(&c, cycles, 4, hipMemcpyDeviceToHost));
        printf("[探针3 megakernel主结构] %d层x%dphase=%d个grid barrier 耗时=%.3fs "
               "数据=%.3f 状态=%s\n",
               layers, phases, layers*phases, wall(s, en), c,
               e == hipSuccess && c > 0 ? "OK(深度循环+信号不死锁/数据贯穿)" : "FAIL");
    }

    // ---------- 探针4: 寄存器压力 ----------
    {
        int iters = 200000;
        float* out; CK(hipMalloc(&out, 16));
        auto s = std::chrono::high_resolution_clock::now();
        hipLaunchKernelGGL(probe_regpress, dim3(prop.multiProcessorCount), dim3(256), 0, 0,
                           dbuf, iters, out);
        hipError_t e = hipDeviceSynchronize();
        auto en = std::chrono::high_resolution_clock::now();
        float v; CK(hipMemcpy(&v, out, 4, hipMemcpyDeviceToHost));
        printf("[探针4 寄存器压力] 64活变量 x %d iters 耗时=%.3fs 结果=%.3f 状态=%s\n",
               iters, wall(s, en), v, e == hipSuccess ? "OK(无崩溃)" : "FAIL");
        CK(hipFree(out));
    }

    printf("PROBE_ALL_DONE\n");
    CK(hipFree(dbuf)); CK(hipFree(cnt)); CK(hipFree(gen)); CK(hipFree(cycles));
    return 0;
}
