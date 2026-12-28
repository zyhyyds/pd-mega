// bindings_hc.hip — pybind entry for hc_decode.hip
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>
#include <optional>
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

static void check_hc_out(
    const std::optional<torch::Tensor>& out, const torch::Tensor& ref,
    at::ScalarType dtype, int64_t numel, const char* name) {
    if (!out.has_value()) return;
    const auto& tensor = *out;
    TORCH_CHECK(tensor.device() == ref.device() && tensor.is_contiguous()
        && tensor.scalar_type() == dtype && tensor.numel() == numel,
        name, " must be contiguous with expected dtype/device/size");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hyper_connection_decode(
    const torch::Tensor& streams, const torch::Tensor& fn,
    const torch::Tensor& base, const torch::Tensor& scale,
    double norm_eps, double hc_eps, int64_t sinkhorn_iters,
    const std::optional<torch::Tensor>& mixes_out = std::nullopt,
    const std::optional<torch::Tensor>& post_out = std::nullopt,
    const std::optional<torch::Tensor>& comb_out = std::nullopt,
    const std::optional<torch::Tensor>& collapsed_out = std::nullopt) {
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
    check_hc_out(mixes_out, streams, torch::kFloat32, HC_PROJ, "mixes");
    check_hc_out(post_out, streams, torch::kFloat32, HC_MULT, "post");
    check_hc_out(comb_out, streams, torch::kFloat32, HC_MULT * HC_MULT, "comb");
    check_hc_out(collapsed_out, streams, torch::kBFloat16, 4096, "collapsed");
    auto mixes = mixes_out.has_value()
        ? *mixes_out : torch::empty({HC_PROJ}, options.dtype(torch::kFloat32));
    auto post = post_out.has_value()
        ? *post_out : torch::empty({1, 1, HC_MULT}, options.dtype(torch::kFloat32));
    auto comb = comb_out.has_value()
        ? *comb_out : torch::empty({1, 1, HC_MULT, HC_MULT}, options.dtype(torch::kFloat32));
    auto collapsed = collapsed_out.has_value()
        ? *collapsed_out : torch::empty({1, 1, 4096}, options);

    const c10::DeviceGuard guard(streams.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(hc_project_kernel, dim3(HC_PROJ), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        fn.data_ptr<float>(), mixes.data_ptr<float>(), static_cast<float>(norm_eps));
    hipLaunchKernelGGL(hc_finalize_kernel, dim3((HC_HIDDEN + 255) / 256), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        mixes.data_ptr<float>(), base.data_ptr<float>(), scale.data_ptr<float>(),
        static_cast<float>(hc_eps), static_cast<int>(sinkhorn_iters),
        post.data_ptr<float>(), comb.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(collapsed.data_ptr()));
    check_hc_hip(hipGetLastError());
    return {post, comb, collapsed};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hyper_connection_decode_norm(
    const torch::Tensor& streams, const torch::Tensor& fn,
    const torch::Tensor& base, const torch::Tensor& scale,
    const torch::Tensor& norm_weight, double norm_eps, double layer_norm_eps,
    double hc_eps, int64_t sinkhorn_iters,
    const std::optional<torch::Tensor>& mixes_out = std::nullopt,
    const std::optional<torch::Tensor>& post_out = std::nullopt,
    const std::optional<torch::Tensor>& comb_out = std::nullopt,
    const std::optional<torch::Tensor>& normed_out = std::nullopt) {
    check_hc_tensor(streams, streams, torch::kBFloat16, "streams");
    check_hc_tensor(fn, streams, torch::kFloat32, "fn");
    check_hc_tensor(base, streams, torch::kFloat32, "base");
    check_hc_tensor(scale, streams, torch::kFloat32, "scale");
    TORCH_CHECK(norm_weight.device() == streams.device() && norm_weight.is_contiguous()
        && norm_weight.numel() == 4096, "norm weight must be contiguous with 4096 elements");
    const bool norm_bf16 = norm_weight.scalar_type() == torch::kBFloat16;
    TORCH_CHECK(norm_bf16 || norm_weight.scalar_type() == torch::kFloat32,
        "norm weight must be bf16 or fp32");
    TORCH_CHECK(streams.numel() == HC_FLAT, "streams must contain 4x4096 elements");
    TORCH_CHECK(fn.numel() == HC_PROJ * HC_FLAT, "fn shape mismatch");
    TORCH_CHECK(base.numel() == HC_PROJ, "base shape mismatch");
    TORCH_CHECK(scale.numel() == 3, "scale shape mismatch");
    TORCH_CHECK(norm_eps >= 0.0 && layer_norm_eps >= 0.0 && hc_eps >= 0.0, "invalid eps");
    TORCH_CHECK(sinkhorn_iters >= 1, "sinkhorn_iters must be >= 1");

    const auto options = streams.options();
    check_hc_out(mixes_out, streams, torch::kFloat32, HC_PROJ, "mixes");
    check_hc_out(post_out, streams, torch::kFloat32, HC_MULT, "post");
    check_hc_out(comb_out, streams, torch::kFloat32, HC_MULT * HC_MULT, "comb");
    check_hc_out(normed_out, streams, torch::kBFloat16, 4096, "normed");
    auto mixes = mixes_out.has_value()
        ? *mixes_out : torch::empty({HC_PROJ}, options.dtype(torch::kFloat32));
    auto post = post_out.has_value()
        ? *post_out : torch::empty({1, 1, HC_MULT}, options.dtype(torch::kFloat32));
    auto comb = comb_out.has_value()
        ? *comb_out : torch::empty({1, 1, HC_MULT, HC_MULT}, options.dtype(torch::kFloat32));
    auto normed = normed_out.has_value()
        ? *normed_out : torch::empty({1, 1, 4096}, options);

    const c10::DeviceGuard guard(streams.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(hc_project_kernel, dim3(HC_PROJ), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        fn.data_ptr<float>(), mixes.data_ptr<float>(), static_cast<float>(norm_eps));
    hipLaunchKernelGGL(hc_finalize_norm_kernel, dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        mixes.data_ptr<float>(), base.data_ptr<float>(), scale.data_ptr<float>(),
        static_cast<float>(hc_eps), static_cast<int>(sinkhorn_iters),
        norm_weight.data_ptr(), norm_bf16 ? 1 : 0, static_cast<float>(layer_norm_eps),
        post.data_ptr<float>(), comb.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(normed.data_ptr()));
    check_hc_hip(hipGetLastError());
    return {post, comb, normed};
}

torch::Tensor hyper_connection_mix(
    const torch::Tensor& streams, const torch::Tensor& branch,
    const torch::Tensor& post, const torch::Tensor& comb,
    const std::optional<torch::Tensor>& out_in = std::nullopt) {
    check_hc_tensor(streams, streams, torch::kBFloat16, "streams");
    check_hc_tensor(branch, streams, torch::kBFloat16, "branch");
    check_hc_tensor(post, streams, torch::kFloat32, "post");
    check_hc_tensor(comb, streams, torch::kFloat32, "comb");
    TORCH_CHECK(streams.numel() == HC_FLAT, "streams must contain 4x4096 elements");
    TORCH_CHECK(branch.numel() == HC_HIDDEN, "branch must contain 4096 elements");
    TORCH_CHECK(post.numel() == HC_MULT, "post shape mismatch");
    TORCH_CHECK(comb.numel() == HC_MULT * HC_MULT, "comb shape mismatch");

    check_hc_out(out_in, streams, torch::kBFloat16, HC_FLAT, "mix out");
    auto out = out_in.has_value() ? *out_in : torch::empty_like(streams);
    const c10::DeviceGuard guard(streams.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(hc_mix_kernel, dim3((HC_HIDDEN + 255) / 256), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        reinterpret_cast<const uint16_t*>(branch.data_ptr()),
        post.data_ptr<float>(), comb.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()));
    check_hc_hip(hipGetLastError());
    return out;
}

torch::Tensor rmsnorm_bf16(
    const torch::Tensor& x, const torch::Tensor& weight, double eps,
    const std::optional<torch::Tensor>& out_in = std::nullopt) {
    check_hc_tensor(x, x, torch::kBFloat16, "x");
    TORCH_CHECK(weight.device() == x.device() && weight.is_contiguous(),
        "weight must be contiguous on the same device");
    const bool weight_bf16 = weight.scalar_type() == torch::kBFloat16;
    TORCH_CHECK(weight_bf16 || weight.scalar_type() == torch::kFloat32,
        "weight must be bf16 or fp32");
    TORCH_CHECK(x.is_cuda() && x.dim() >= 1, "x must be a CUDA tensor with at least one dim");
    const auto n = x.size(-1);
    TORCH_CHECK(n > 0 && n <= 8192, "rmsnorm hidden size out of range");
    TORCH_CHECK(x.numel() == n, "rmsnorm expects a single row");
    TORCH_CHECK(weight.numel() == n, "rmsnorm weight shape mismatch");
    TORCH_CHECK(eps >= 0.0, "invalid eps");

    check_hc_out(out_in, x, torch::kBFloat16, x.numel(), "norm out");
    auto out = out_in.has_value() ? *out_in : torch::empty_like(x);
    const c10::DeviceGuard guard(x.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(rmsnorm_bf16_kernel, dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x.data_ptr()), weight.data_ptr(),
        weight_bf16 ? 1 : 0, reinterpret_cast<uint16_t*>(out.data_ptr()),
        static_cast<int>(n), static_cast<float>(eps));
    check_hc_hip(hipGetLastError());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("hyper_connection_decode", &hyper_connection_decode,
        pybind11::arg("streams"), pybind11::arg("fn"), pybind11::arg("base"),
        pybind11::arg("scale"), pybind11::arg("norm_eps"), pybind11::arg("hc_eps"),
        pybind11::arg("sinkhorn_iters"),
        pybind11::arg("mixes_out") = pybind11::none(),
        pybind11::arg("post_out") = pybind11::none(),
        pybind11::arg("comb_out") = pybind11::none(),
        pybind11::arg("collapsed_out") = pybind11::none());
    module.def("hyper_connection_decode_norm", &hyper_connection_decode_norm,
        pybind11::arg("streams"), pybind11::arg("fn"), pybind11::arg("base"),
        pybind11::arg("scale"), pybind11::arg("norm_weight"),
        pybind11::arg("norm_eps"), pybind11::arg("layer_norm_eps"),
        pybind11::arg("hc_eps"), pybind11::arg("sinkhorn_iters"),
        pybind11::arg("mixes_out") = pybind11::none(),
        pybind11::arg("post_out") = pybind11::none(),
        pybind11::arg("comb_out") = pybind11::none(),
        pybind11::arg("normed_out") = pybind11::none());
    module.def("hyper_connection_mix", &hyper_connection_mix,
        pybind11::arg("streams"), pybind11::arg("branch"), pybind11::arg("post"),
        pybind11::arg("comb"), pybind11::arg("out") = pybind11::none());
    module.def("rmsnorm_bf16", &rmsnorm_bf16,
        pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("eps"),
        pybind11::arg("out") = pybind11::none());
}
