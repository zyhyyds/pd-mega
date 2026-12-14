// bindings_v4.hip — 分阶段 MoE bindings（阶段 1：kernel 接入骨架）
// 与原 moe_bindings.hip 的区别：
//   1. 四个独立入口（dispatch/gemm1/gemm2/combine），对应 megakernel.py 的 KernelHooks
//   2. workspace 显式创建并由 Python 侧持有（避免局部 Tensor 析构与 caching allocator 竞态——VMFault 嫌疑源）
//   3. 每阶段显式同步（原型正确性优先；异步流优化属阶段 2）
// 编译: torch.utils.cpp_extension.load，环境 GPU_ARCHS=gfx936 / PYTORCH_ROCM_ARCH=gfx936

#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <map>
#include <string>
#include "moe_kernels.hip"

#define BLOCK 256
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("HIP ERR %s@%d: %s\n", #x, __LINE__, hipGetErrorString(e_)); \
    TORCH_CHECK(false, "HIP error"); } } while(0)

using TensorMap = std::map<std::string, torch::Tensor>;

// ---------- workspace 显式创建（Python 侧持有引用） ----------
TensorMap make_workspace(int64_t E, int64_t R, int64_t H, int64_t I,
                         torch::Tensor ref) {
    auto bopt = ref.options();
    auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(bopt.device());
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(bopt.device());
    TensorMap ws;
    ws["hist"]       = torch::zeros({E}, iopt);
    ws["cursor"]     = torch::zeros({E}, iopt);
    ws["eoff"]       = torch::zeros({E + 1}, iopt);
    ws["sorted_tok"] = torch::empty({R}, iopt);
    ws["route_w"]    = torch::empty({R}, fopt);
    ws["inv_pos"]    = torch::empty({R}, iopt);
    ws["act"]        = torch::empty({R, I}, bopt);
    ws["rout"]       = torch::empty({R, H}, fopt);
    return ws;
}

// ---------- phase 0: dispatch（hist 清零 + count + plan + scatter） ----------
void moe_dispatch(torch::Tensor X, torch::Tensor eidx, torch::Tensor topk_w,
                  int64_t E, TensorMap& ws) {
    int T = X.size(0), K = eidx.size(1);
    int R = T * K;
    hipStream_t st = nullptr;

    CK(hipMemsetAsync(ws["hist"].data_ptr<int>(), 0, E * sizeof(int), st));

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
    CK(hipDeviceSynchronize());
}

// ---------- phase 1: GEMM1 + SwiGLU ----------
void moe_gemm1(torch::Tensor X, torch::Tensor W12, int64_t E, int64_t I, int64_t K,
               TensorMap& ws) {
    int T = X.size(0), H = X.size(1);
    int R = T * (int)K;
    hipStream_t st = nullptr;
    moe_gemm1_swiglu_kernel<<<dim3(R), dim3(BLOCK), 0, st>>>(
        reinterpret_cast<const uint16_t*>(X.data_ptr()),
        ws["sorted_tok"].data_ptr<int>(), ws["eoff"].data_ptr<int>(),
        (int)E, (int)R, (int)H, (int)I, (int)K,
        reinterpret_cast<const uint16_t*>(W12.data_ptr()),
        reinterpret_cast<uint16_t*>(ws["act"].data_ptr()));
    CK(hipDeviceSynchronize());
}

// ---------- phase 2: GEMM2 ----------
void moe_gemm2(torch::Tensor Wout, int64_t E, int64_t H, int64_t I, int64_t T, int64_t K,
               TensorMap& ws) {
    int R = (int)(T * K);
    hipStream_t st = nullptr;
    moe_gemm2_kernel<<<dim3(R, (unsigned)((H + BLOCK - 1) / BLOCK)), dim3(BLOCK), 0, st>>>(
        reinterpret_cast<const uint16_t*>(ws["act"].data_ptr()),
        ws["eoff"].data_ptr<int>(), (int)E, R, (int)H, (int)I,
        reinterpret_cast<const uint16_t*>(Wout.data_ptr()),
        ws["rout"].data_ptr<float>());
    CK(hipDeviceSynchronize());
}

// ---------- phase 3: combine ----------
torch::Tensor moe_combine(torch::Tensor topk_w, int64_t T, int64_t H, int64_t K,
                          int64_t E, TensorMap& ws, torch::Tensor out) {
    int R = (int)(T * K);
    hipStream_t st = nullptr;
    moe_combine_kernel<<<dim3((unsigned)T), dim3(BLOCK), 0, st>>>(
        ws["rout"].data_ptr<float>(), ws["sorted_tok"].data_ptr<int>(),
        ws["route_w"].data_ptr<float>(), ws["inv_pos"].data_ptr<int>(),
        R, (int)K, (int)T, (int)H,
        reinterpret_cast<uint16_t*>(out.data_ptr()));
    CK(hipDeviceSynchronize());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("make_workspace", &make_workspace, "显式创建 workspace（返回 dict of tensors）");
    m.def("moe_dispatch", &moe_dispatch);
    m.def("moe_gemm1", &moe_gemm1);
    m.def("moe_gemm2", &moe_gemm2);
    m.def("moe_combine", &moe_combine);
}
