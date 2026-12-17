// bindings_hc.hip — pybind entry for hc_decode.hip
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>
#include <tuple>
#include "hc_decode.hip"

static void check_hc_hip(hipError_t status) {
    TORCH_CHECK(status == hipSuccess, hipGetErrorString(status));
}

static void check_hc_tensor(
    const torch::Tensor& tensor, const torch::Tensor& ref,
    at::ScalarType dtype, const char* name) {
    TORCH_CHECK(tensor.device() == ref.device() && tensor.is_contiguous()
        && tensor.scalar_type() == dtype, name, " must be contiguous with expected dtype/device");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hyper_connection_decode(
    const torch::Tensor& streams, const torch::Tensor& fn,
    const torch::Tensor& base, const torch::Tensor& scale,
    double norm_eps, double hc_eps, int64_t sinkhorn_iters) {
    check_hc_tensor(streams, streams, torch::kBFloat16, "streams");
    check_hc_tensor(fn, streams, torch::kFloat32, "fn");
    check_hc_tensor(base, streams, torch::kFloat32, "base");
    check_hc_tensor(scale, streams, torch::kFloat32, "scale");
    TORCH_CHECK(streams.numel() == HC_FLAT, "streams must contain 4x4096 elements");
    TORCH_CHECK(fn.numel() == HC_PROJ * HC_FLAT, "fn shape mismatch");
    TORCH_CHECK(base.numel() == HC_PROJ, "base shape mismatch");
    TORCH_CHECK(scale.numel() == 3, "scale shape mismatch");
    TORCH_CHECK(norm_eps >= 0.0 && hc_eps >= 0.0, "invalid eps");
    TORCH_CHECK(sinkhorn_iters >= 1, "sinkhorn_iters must be >= 1");

    const auto options = streams.options();
    auto mixes = torch::empty({HC_PROJ}, options.dtype(torch::kFloat32));
    auto post = torch::empty({1, 1, HC_MULT}, options.dtype(torch::kFloat32));
    auto comb = torch::empty({1, 1, HC_MULT, HC_MULT}, options.dtype(torch::kFloat32));
    auto collapsed = torch::empty({1, 1, 4096}, options);

    const c10::DeviceGuard guard(streams.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(hc_project_kernel, dim3(HC_PROJ), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        fn.data_ptr<float>(), mixes.data_ptr<float>(), static_cast<float>(norm_eps));
    hipLaunchKernelGGL(hc_finalize_kernel, dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        mixes.data_ptr<float>(), base.data_ptr<float>(), scale.data_ptr<float>(),
        static_cast<float>(hc_eps), static_cast<int>(sinkhorn_iters),
        post.data_ptr<float>(), comb.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(collapsed.data_ptr()));
    check_hc_hip(hipGetLastError());
    return {post, comb, collapsed};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("hyper_connection_decode", &hyper_connection_decode);
}
