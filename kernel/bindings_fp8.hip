// bindings_fp8.hip — FP8 版分阶段 bindings（自包含单编译单元）
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <map>
#include <string>
#include "moe_kernels.hip"

#define CK2(x) do { hipError_t e_=(x); if(e_!=hipSuccess){     printf("HIP ERR %s@%d: %s\n",#x,__LINE__,hipGetErrorString(e_)); \
    TORCH_CHECK(false, "HIP error"); } } while(0)

using TensorMap = std::map<std::string, torch::Tensor>;

// warp 归约（wave64，来自 gemm_opt.hip）
__device__ __forceinline__ float warp_reduce(float v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1)
        v += __shfl_xor(v, off, 64);
    return v;
}



__device__ __forceinline__ float fp8_e4m3_to_f32_t(unsigned char b,
                                                    const uint16_t* __restrict__ subtbl) {
    uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    uint32_t em = b & 0x7Fu;
    uint32_t e4 = em >> 3, m4 = em & 7u;
    if (e4 == 0) {
        // 次正规精确: bf16 表值（subtbl[m4]，含符号）——m4=0 时为 0
        unsigned short bv = subtbl[m4];
        float v = bf2f(bv);
        return sign ? -v : v;
    }
    return __uint_as_float(sign | ((e4 + 120u) << 23) | (m4 << 20));
}

// 向量化读 8 个 fp8（uint4 = 8B）转 f32 点积（x 为 bf16）
__device__ __forceinline__ float fp8_dot8(const unsigned char* __restrict__ w,
                                          const uint16_t* __restrict__ x,
                                          int k0, int k1,
                                          const uint16_t* __restrict__ subtbl) {
    float acc = 0.f;
    int k = k0;
    // 对齐保护: uint4 需 8B 对齐（fp8 每 8 元素）
    for (; k < k1 && (((k - k0) % 8 != 0) || ((uintptr_t)(w + k) & 7)); ++k)
        acc += fp8_e4m3_to_f32_t(w[k], subtbl) * bf2f(x[k]);
    for (; k + 8 <= k1; k += 8) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w + k);
        const uint4* x4 = reinterpret_cast<const uint4*>(x + k);
        uint4 wb = *w4, xb = *x4;
        unsigned char wb_arr[8] = { (unsigned char)(wb.x & 0xFF), (unsigned char)(wb.x >> 8),
                                    (unsigned char)(wb.x >> 16), (unsigned char)(wb.x >> 24),
                                    (unsigned char)(wb.y & 0xFF), (unsigned char)(wb.y >> 8),
                                    (unsigned char)(wb.y >> 16), (unsigned char)(wb.y >> 24) };
        unsigned short x_arr[8] = { (unsigned short)(xb.x & 0xFFFF), (unsigned short)(xb.x >> 16),
                                    (unsigned short)(xb.y & 0xFFFF), (unsigned short)(xb.y >> 16),
                                    (unsigned short)(xb.z & 0xFFFF), (unsigned short)(xb.z >> 16),
                                    (unsigned short)(xb.w & 0xFFFF), (unsigned short)(xb.w >> 16) };
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc += fp8_e4m3_to_f32_t(wb_arr[j], subtbl) * bf2f(x_arr[j]);
    }
    for (; k < k1; ++k) acc += fp8_e4m3_to_f32_t(w[k], subtbl) * bf2f(x[k]);
    return acc;
}



// ---------- FP8 版 GEMM1 + SwiGLU ----------
// W12_e4m3: [E, 2I, H] fp8 字节；scale12: [E, 2I] f32（per-output-col）
// g = (Σ x_k * w_fp8) * scale12[e*2I+col]; u 同理; Act = silu(g)*u

__global__ void moe_gemm1_fp8(
    const uint16_t* __restrict__ subtbl,
    const uint16_t* __restrict__ X,       // [T,H] bf16
    const int* __restrict__ sorted_tok,
    const int* __restrict__ eoff,
    int E, int R, int H, int I, int K,
    const unsigned char* __restrict__ W12_e4m3,
    const float* __restrict__ scale12,
    float* __restrict__ Act)                 // f32 中间（对齐 transformers 反量化路径）
{
    __shared__ __attribute__((aligned(16))) uint16_t sxr[4096];
    int p = blockIdx.x;
    int col_block = blockIdx.y;
    int warp = threadIdx.x / 64;          // wave64: 4 warp
    int lane = threadIdx.x % 64;
    int col = col_block * 4 + warp;
    if (col >= I) return;

    __shared__ int s_e, s_t;
    if (threadIdx.x == 0) {
        int lo = 0, hi = E;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (eoff[mid + 1] <= p) lo = mid + 1; else hi = mid; }
        s_e = lo; s_t = sorted_tok[p] / K;
    }
    __syncthreads();
    int e = s_e, t = s_t;
    if (e >= E || eoff[e] == eoff[e + 1]) return;

    const uint16_t* xrow = X + (size_t)t * H;
    for (int k = threadIdx.x; k < H; k += blockDim.x) sxr[k] = xrow[k];
    __syncthreads();

    int seg = (H + 63) / 64;
    int k0 = lane * seg, k1 = min(k0 + seg, H);

    const unsigned char* wg = W12_e4m3 + ((size_t)e * 2 * I + col) * H;
    const unsigned char* wu = wg + (size_t)I * H;

    float g = fp8_dot8(wg, sxr, k0, k1, subtbl);
    float u = fp8_dot8(wu, sxr, k0, k1, subtbl);
    g = warp_reduce(g) * scale12[(size_t)e * 2 * I + col];      // per-channel scale 移出内循环
    u = warp_reduce(u) * scale12[(size_t)e * 2 * I + col];
    if (lane == 0) {
        g = fminf(g, 10.0f);                      // swiglu_limit: gate.clamp(max=limit)
        u = fminf(fmaxf(u, -10.0f), 10.0f);       // up.clamp(-limit, limit)
        Act[(size_t)p * I + col] = g / (1.0f + expf(-g)) * u;
    }
}

// ---------- FP8 版 GEMM2 ----------
// Wout_e4m3: [E, H, I] fp8；scale_wout: [E, H] f32
__global__ void moe_gemm2_fp8(
    const uint16_t* __restrict__ subtbl,
    const float* __restrict__ Act,           // [R,I] f32
    const int* __restrict__ sorted_tok,
    const int* __restrict__ eoff,
    int E, int R, int H, int I, int K,
    const unsigned char* __restrict__ Wout_e4m3,
    const float* __restrict__ scale_wout,
    float* __restrict__ Rout)
{
    int p = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= H) return;

    int lo = 0, hi = E;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (eoff[mid + 1] <= p) lo = mid + 1; else hi = mid; }
    int e = lo;
    if (e >= E || eoff[e] == eoff[e + 1]) { Rout[(size_t)p * H + col] = 0.f; return; }

    const float* arow = Act + (size_t)p * I;
    const unsigned char* w = Wout_e4m3 + ((size_t)e * H + col) * I;

    float acc = 0.f;
    int kk = 0;
    for (; kk + 8 <= I; kk += 8) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w + kk);
        uint4 wb = *w4;
        unsigned char wb_arr[8] = { (unsigned char)(wb.x & 0xFF), (unsigned char)(wb.x >> 8),
                                    (unsigned char)(wb.x >> 16), (unsigned char)(wb.x >> 24),
                                    (unsigned char)(wb.y & 0xFF), (unsigned char)(wb.y >> 8),
                                    (unsigned char)(wb.y >> 16), (unsigned char)(wb.y >> 24) };
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc += fp8_e4m3_to_f32_t(wb_arr[j], subtbl) * arow[kk + j];
    }
    for (; kk < I; ++kk) acc += fp8_e4m3_to_f32_t(w[kk], subtbl) * bf2f(arow[kk]);
    Rout[(size_t)p * H + col] = acc * scale_wout[(size_t)e * H + col];   // per-channel scale
}

TensorMap make_workspace_fp8(int64_t E, int64_t R, int64_t H, int64_t I, torch::Tensor ref) {
    printf("[C++] make_workspace enter dev=%d\n", (int)ref.device().index()); fflush(stdout);
    CK2(hipSetDevice(ref.device().index()));
    printf("[C++] setDevice OK\n"); fflush(stdout);
    auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(ref.device());
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(ref.device());
    auto bopt = ref.options();
    TensorMap ws;
    ws["hist"]       = torch::zeros({E}, iopt);
    ws["cursor"]     = torch::zeros({E}, iopt);
    ws["eoff"]       = torch::zeros({E + 1}, iopt);
    ws["sorted_tok"] = torch::empty({R}, iopt);
    ws["route_w"]    = torch::empty({R}, fopt);
    ws["inv_pos"]    = torch::empty({R}, iopt);
    ws["act"]        = torch::empty({R, I}, fopt);
    ws["rout"]       = torch::empty({R, H}, fopt);
    printf("[C++] workspace 分配完成\n"); fflush(stdout);
    return ws;
}

// 单 kernel 入口（fault 定位）
void moe_count_only(torch::Tensor eidx, int64_t E, int64_t R, torch::Tensor hist) {
    hipStream_t st = nullptr;
    int grid1 = (R + BLOCK - 1) / BLOCK;
    moe_count_kernel<<<grid1, BLOCK, 0, st>>>(eidx.data_ptr<int>(), R, (int)E, hist.data_ptr<int>());
    CK2(hipDeviceSynchronize());
}
void moe_plan_only(torch::Tensor hist, int64_t E, torch::Tensor eoff, torch::Tensor cursor) {
    moe_plan_kernel<<<1, 1, 0, nullptr>>>(hist.data_ptr<int>(), (int)E,
        eoff.data_ptr<int>(), cursor.data_ptr<int>());
    CK2(hipDeviceSynchronize());
}
void moe_scatter_only(torch::Tensor eidx, torch::Tensor topk_w, int64_t E, int64_t R,
                      torch::Tensor eoff, torch::Tensor cursor, torch::Tensor sorted_tok,
                      torch::Tensor route_w, torch::Tensor inv_pos) {
    int grid1 = (R + BLOCK - 1) / BLOCK;
    moe_scatter_kernel<<<grid1, BLOCK, 0, nullptr>>>(
        eidx.data_ptr<int>(), topk_w.data_ptr<float>(), R, (int)E,
        eoff.data_ptr<int>(), cursor.data_ptr<int>(),
        sorted_tok.data_ptr<int>(), route_w.data_ptr<float>(),
        inv_pos.data_ptr<int>());
    CK2(hipDeviceSynchronize());
}

// phase 0: dispatch
void moe_dispatch_fp8(torch::Tensor X, torch::Tensor eidx, torch::Tensor topk_w,
                      int64_t E, TensorMap& ws) {
    CK2(hipSetDevice(X.device().index()));
    int T = X.size(0), K = eidx.size(1);
    int R = T * K;
    hipStream_t st = nullptr;
    CK2(hipMemsetAsync(ws["hist"].data_ptr<int>(), 0, E * sizeof(int), st));
    int grid1 = (R + BLOCK - 1) / BLOCK;
    moe_count_kernel<<<grid1, BLOCK, 0, st>>>(
        eidx.data_ptr<int>(), R, (int)E, ws["hist"].data_ptr<int>());
    moe_plan_kernel<<<1, 1, 0, st>>>(
        ws["hist"].data_ptr<int>(), (int)E, ws["eoff"].data_ptr<int>(),
        ws["cursor"].data_ptr<int>());
    moe_scatter_kernel<<<grid1, BLOCK, 0, st>>>(
        eidx.data_ptr<int>(), topk_w.data_ptr<float>(), R, (int)E,
        ws["eoff"].data_ptr<int>(), ws["cursor"].data_ptr<int>(),
        ws["sorted_tok"].data_ptr<int>(), ws["route_w"].data_ptr<float>(),
        ws["inv_pos"].data_ptr<int>());
    CK2(hipDeviceSynchronize());
}

// phase 1: GEMM1+SwiGLU（FP8 权重 + per-col scale 内嵌）
void gemm1_fp8_stage(torch::Tensor X, torch::Tensor W12_e4m3, torch::Tensor scale12,
                     torch::Tensor subtbl,
                     int64_t E, int64_t I, int64_t K, TensorMap& ws) {
    CK2(hipSetDevice(X.device().index()));
    int T = X.size(0), H = X.size(1);
    int R = T * (int)K;
    moe_gemm1_fp8<<<dim3(R, (unsigned)((I + 3) / 4)), dim3(BLOCK), 0, nullptr>>>(
        (const unsigned short*)subtbl.data_ptr(),
        reinterpret_cast<const uint16_t*>(X.data_ptr()),
        ws["sorted_tok"].data_ptr<int>(), ws["eoff"].data_ptr<int>(),
        (int)E, R, (int)H, (int)I, (int)K,
        W12_e4m3.data_ptr<unsigned char>(),
        scale12.data_ptr<float>(),
        ws["act"].data_ptr<float>());
    CK2(hipDeviceSynchronize());
}

// phase 2: GEMM2（FP8）
void gemm2_fp8_stage(torch::Tensor Wout_e4m3, torch::Tensor scale_wout,
                     torch::Tensor subtbl,
                     int64_t E, int64_t H, int64_t I, int64_t T, int64_t K, TensorMap& ws) {
    CK2(hipSetDevice(Wout_e4m3.device().index()));
    int R = (int)(T * K);
    moe_gemm2_fp8<<<dim3(R, (unsigned)((H + 255) / 256)), dim3(BLOCK), 0, nullptr>>>(
        (const unsigned short*)subtbl.data_ptr(),
        ws["act"].data_ptr<float>(),
        ws["sorted_tok"].data_ptr<int>(), ws["eoff"].data_ptr<int>(),
        (int)E, R, (int)H, (int)I, (int)K,
        Wout_e4m3.data_ptr<unsigned char>(),
        scale_wout.data_ptr<float>(),
        ws["rout"].data_ptr<float>());
    CK2(hipDeviceSynchronize());
}

// phase 3: combine
torch::Tensor combine_fp8_stage(torch::Tensor topk_w, int64_t T, int64_t H, int64_t K,
                                TensorMap& ws, torch::Tensor out) {
    CK2(hipSetDevice(out.device().index()));
    int R = (int)(T * K);
    moe_combine_kernel<<<dim3((unsigned)T), dim3(BLOCK), 0, nullptr>>>(
        ws["rout"].data_ptr<float>(), ws["sorted_tok"].data_ptr<int>(),
        ws["route_w"].data_ptr<float>(), ws["inv_pos"].data_ptr<int>(),
        R, (int)K, (int)T, (int)H,
        reinterpret_cast<uint16_t*>(out.data_ptr()));
    CK2(hipDeviceSynchronize());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("make_workspace_fp8", &make_workspace_fp8);
    m.def("moe_count_only", &moe_count_only);
    m.def("moe_plan_only", &moe_plan_only);
    m.def("moe_scatter_only", &moe_scatter_only);
    m.def("moe_dispatch_fp8", &moe_dispatch_fp8);
    m.def("moe_gemm1_fp8", &gemm1_fp8_stage);
    m.def("moe_gemm2_fp8", &gemm2_fp8_stage);
    m.def("moe_combine_fp8", &combine_fp8_stage);
}
