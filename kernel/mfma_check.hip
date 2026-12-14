// mfma_check.hip — gfx936 MFMA 指令查证：编译支持 + 布局数值验证 + 单指令吞吐
// 编译: /opt/dtk/bin/hipcc -O3 -o mfma_check mfma_check.hip
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { hipError_t e_=(x); if(e_!=hipSuccess){ \
  printf("HIP ERR %s@%d: %s\n",#x,__LINE__,hipGetErrorString(e_)); exit(1);} } while(0)

typedef float float4_t __attribute__((ext_vector_type(4)));
typedef float float2_t __attribute__((ext_vector_type(2)));

// 布局假设（16x16x16 bf16 MFMA）：
//   A[16x16] bf16: lane l -> 行 l%16, 列块 (l/16)*4..+3（每 lane 4 元素, float2）
//   B[16x16] bf16: lane l -> 列 l%16, k 块 (l/16)*4..+3（每 lane 4 元素, float2）
//   C[16x16] f32:  lane l -> 行 l/4, 列块 (l%4)*4..+3（每 lane 4 个 f32, float4）
__global__ void mfma_layout_test(const unsigned short* A, const unsigned short* B,
                                 float* C, int iters) {
    int lane = threadIdx.x & 63;
    int wave = blockIdx.x;
    // 打包 A/B 输入（每 lane 2 个 f32 = 4 个 bf16）
    float2_t a, b;
    unsigned short* ap = (unsigned short*)&a;
    unsigned short* bp = (unsigned short*)&b;
    int arow = lane % 16, acol = (lane / 16) * 4;
    int bcol = lane % 16, brow = (lane / 16) * 4;
    for (int j = 0; j < 4; ++j) {
        ap[j] = A[arow * 16 + acol + j];
        bp[j] = B[(brow + j) * 16 + bcol];
    }
    float4_t c = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < iters; ++i) {
        c = __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0);
    }
    // 写出 C: lane l -> 行 l/4, 列 (l%4)*4..+3
    int crow = lane / 4, ccol = (lane % 4) * 4;
    for (int j = 0; j < 4; ++j) C[wave * 256 + crow * 16 + ccol + j] = c[j];
}

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(hipSetDevice(dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    int waves_total = prop.multiProcessorCount * 4;
    printf("设备: %s CU=%d\n", prop.name, prop.multiProcessorCount);

    // 输入: A[i][j]=i+1, B[k][n]=k+1 → 期望 C[i][n]=(i+1)*136
    unsigned short *hA = (unsigned short*)malloc(256*2), *hB = (unsigned short*)malloc(256*2);
    float* hC = (float*)malloc(waves_total * 256 * 4);
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) { hA[i*16+j] = __bfloat16_as_ushort(__float2bfloat16(i+1.0f)); hB[i*16+j] = __bfloat16_as_ushort(__float2bfloat16(i+1.0f)); }
    unsigned short *dA, *dB; float *dC;
    CK(hipMalloc(&dA, 256*2)); CK(hipMalloc(&dB, 256*2)); CK(hipMalloc(&dC, waves_total*256*4));
    CK(hipMemcpy(dA, hA, 256*2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dB, hB, 256*2, hipMemcpyHostToDevice));

    // ---- 布局数值验证（1 次 MFMA）----
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    int nwaves_launch = prop.multiProcessorCount;
    hipLaunchKernelGGL(mfma_layout_test, dim3(nwaves_launch), dim3(64), 0, 0, dA, dB, dC, 1);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(hC, dC, nwaves_launch*256*4, hipMemcpyDeviceToHost));
    int mism = 0;
    float expect_base = 136.0f;  // sum_{k=1..16} k
    for (int l = 0; l < 64; ++l) {
        int crow = l / 4, ccol = (l % 4) * 4;
        for (int j = 0; j < 4; ++j) {
            float got = hC[crow * 16 + ccol + j];
            float exp = (crow + 1.0f) * expect_base;
            if (fabsf(got - exp) > 0.5f) {
                if (mism < 4) printf("  布局不匹配 lane=%d c[%d][%d]=%.1f 期望=%.1f\n", l, crow, ccol+j, got, exp);
                mism++;
            }
        }
    }
    printf(mism == 0 ? "[布局] 16x16x16 bf16 MFMA 布局假设: 正确 ✅\n"
                     : "[布局] 不匹配 %d 处（需按输出 pattern 修正布局）\n", mism);

    // ---- 单指令吞吐（1e5 次/wave）----
    int iters = 100000;
    CK(hipEventRecord(e0));
    hipLaunchKernelGGL(mfma_layout_test, dim3(nwaves_launch), dim3(64), 0, 0, dA, dB, dC, iters);
    CK(hipEventRecord(e1)); CK(hipDeviceSynchronize());
    float ms; CK(hipEventElapsedTime(&ms, e0, e1));
    double tflops = (double)iters * 16 * 16 * 16 * 2 * nwaves_launch / (ms * 1e-3) / 1e12;
    printf("[吞吐] %d waves x %d 次 MFMA: %.3f ms = %.1f TFLOPS（卡标称 FP16 480/376 档）\n",
           nwaves_launch, iters, ms, tflops);
    printf("MFMA_CHECK_DONE\n");
    return 0;
}
