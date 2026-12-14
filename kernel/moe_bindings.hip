// MoE kernel 的 C++ 封装层：分配 workspace、启动 kernel、返回结果
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "moe_kernels.hip"

namespace {

struct Workspace {
    torch::Tensor hist, cursor, eoff, sorted_tok, route_w, act, rout, inv_pos;
};

Workspace make_ws(int E, int R, int H, int I, const torch::TensorOptions& iopt,
                  const torch::TensorOptions& bopt, const torch::TensorOptions& fopt) {
    return Workspace{
        torch::empty({E}, iopt),
        torch::empty({E}, iopt),
        torch::empty({E + 1}, iopt),
        torch::empty({R}, iopt),
        torch::empty({R}, fopt),
        torch::empty({R}, iopt),
        torch::empty({R, I}, bopt),
        torch::empty({R, H}, fopt),
    };
}

} // namespace

torch::Tensor moe_forward(
    torch::Tensor X,          // [T,H] bf16
    torch::Tensor eidx,       // [T,K] int32
    torch::Tensor topk_w,     // [T,K] float32
    torch::Tensor W12,        // [E,2I,H] bf16
    torch::Tensor Wout,       // [E,H,I] bf16
    int64_t I)
{
    int T = X.size(0), H = X.size(1), K = eidx.size(1);
    int E = W12.size(0), R = T * K;

    auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto ws = make_ws(E, R, H, (int)I, iopt, X.options(), fopt);
    auto out = torch::empty({T, H}, X.options());

    // 第一版先用默认 stream，避免 cudaStream_t/hipStream_t 转换问题
    hipStream_t st = nullptr;
    hipMemsetAsync(ws.hist.data_ptr<int>(), 0, E * sizeof(int), st);

    int grid1 = (R + BLOCK - 1) / BLOCK;
    moe_count_kernel<<<grid1, BLOCK, 0, st>>>(
        eidx.data_ptr<int>(), R, E, ws.hist.data_ptr<int>());

    moe_plan_kernel<<<1, 1, 0, st>>>(
        ws.hist.data_ptr<int>(), E, ws.eoff.data_ptr<int>(), ws.cursor.data_ptr<int>());

    moe_scatter_kernel<<<grid1, BLOCK, 0, st>>>(
        eidx.data_ptr<int>(), topk_w.data_ptr<float>(), R, E,
        ws.eoff.data_ptr<int>(), ws.cursor.data_ptr<int>(),
        ws.sorted_tok.data_ptr<int>(), ws.route_w.data_ptr<float>(),
        ws.inv_pos.data_ptr<int>());

    dim3 g2(R), b2(BLOCK);
    moe_gemm1_swiglu_kernel<<<g2, b2, 0, st>>>(
        reinterpret_cast<const uint16_t*>(X.data_ptr()),
        ws.sorted_tok.data_ptr<int>(), ws.eoff.data_ptr<int>(),
        E, R, H, (int)I, K,
        reinterpret_cast<const uint16_t*>(W12.data_ptr()),
        reinterpret_cast<uint16_t*>(ws.act.data_ptr()));

    moe_gemm2_kernel<<<dim3(R,(H+BLOCK-1)/BLOCK), BLOCK, 0, st>>>(
        reinterpret_cast<const uint16_t*>(ws.act.data_ptr()),
        ws.eoff.data_ptr<int>(), E, R, H, (int)I,
        reinterpret_cast<const uint16_t*>(Wout.data_ptr()),
        ws.rout.data_ptr<float>());

    dim3 g3(T), b3(BLOCK);
    moe_combine_kernel<<<g3, b3, 0, st>>>(
        ws.rout.data_ptr<float>(), ws.sorted_tok.data_ptr<int>(),
        ws.route_w.data_ptr<float>(), ws.inv_pos.data_ptr<int>(), R, K, T, H,
        reinterpret_cast<uint16_t*>(out.data_ptr()));

    // 同步确保 kernel 完成后 workspace 才能被缓存分配器回收
    hipDeviceSynchronize();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("moe_forward", &moe_forward, "MoE forward (baseline kernel)");
}
