#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>
#include <optional>
#include "moe_megakernel.hip"
#include "bf16_gemv.hip"

static void check_hip(hipError_t status) {
    TORCH_CHECK(status == hipSuccess, hipGetErrorString(status));
}

static int decode_grid_limit(const torch::Tensor& input) {
    const c10::DeviceGuard guard(input.device());
    int blocks_per_cu = 0;
    int cu_count = 0;
    check_hip(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_cu, moe_megakernel, DECODE_BLOCK_SIZE, 0));
    check_hip(hipDeviceGetAttribute(
        &cu_count, hipDeviceAttributeMultiprocessorCount, input.get_device()));
    const int blocks = blocks_per_cu * cu_count;
    TORCH_CHECK(blocks > 0, "Megakernel cannot establish a resident grid");
    return blocks;
}

static int decode_grid_size(const torch::Tensor& input) {
    return std::min(512, decode_grid_limit(input));
}

static void check_tensor(
    const torch::Tensor& tensor, const torch::Tensor& input,
    at::ScalarType dtype, const char* name) {
    TORCH_CHECK(tensor.device() == input.device() && tensor.is_contiguous()
        && tensor.scalar_type() == dtype,
        name, " must be contiguous and have the expected dtype on ", input.device());
}

static void moe_decode(
    const torch::Tensor& input, const torch::Tensor& experts,
    const torch::Tensor& route_weights, const torch::Tensor& gate_up,
    const torch::Tensor& gate_up_scale, const torch::Tensor& down,
    const torch::Tensor& down_scale, const torch::Tensor& output,
    const torch::Tensor& act, const torch::Tensor& routed,
    const torch::Tensor& xq, const torch::Tensor& actq,
    const torch::Tensor& scales, const torch::Tensor& counters,
    int blocks, double limit, int64_t phase_base = -1) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.size(0) == 1,
        "Megakernel requires one decode token on a DCU");
    const auto hidden = input.size(1);
    TORCH_CHECK(hidden > 0 && hidden <= MAX_HIDDEN_SIZE && hidden % 4 == 0,
        "Unsupported hidden size");
    TORCH_CHECK(gate_up.dim() == 3 && down.dim() == 3, "Expected rank-3 expert weights");
    const auto expert_count = gate_up.size(0);
    const auto intermediate = down.size(2);
    const auto routes = experts.numel();
    TORCH_CHECK(expert_count > 0 && intermediate > 0 && routes > 0,
        "Expected non-empty weights and routes");
    TORCH_CHECK(intermediate % 4 == 0, "intermediate must be a multiple of 4");
    TORCH_CHECK(gate_up.size(1) == 2 * intermediate && gate_up.size(2) == hidden
        && down.size(0) == expert_count && down.size(1) == hidden,
        "Expert weight shapes do not match activations");
    TORCH_CHECK(gate_up_scale.numel() == expert_count * 2 * intermediate
        && down_scale.numel() == expert_count * hidden, "Invalid expert scale sizes");
    TORCH_CHECK(route_weights.numel() == routes && output.sizes() == input.sizes()
        && act.numel() == routes * intermediate && routed.numel() == routes * hidden
        && xq.numel() == hidden && actq.numel() == routes * intermediate
        && scales.numel() == routes + 1 && counters.numel() == 2,
        "Invalid route or workspace sizes");
    TORCH_CHECK(blocks > 0 && blocks <= 1024, "Invalid Megakernel grid size");

    check_tensor(input, input, torch::kBFloat16, "input");
    check_tensor(experts, input, torch::kInt32, "experts");
    check_tensor(route_weights, input, torch::kFloat32, "route weights");
    check_tensor(gate_up, input, torch::kChar, "gate/up int8 weights");
    check_tensor(down, input, torch::kChar, "down int8 weights");
    check_tensor(gate_up_scale, input, torch::kFloat32, "gate/up scales");
    check_tensor(down_scale, input, torch::kFloat32, "down scales");
    check_tensor(output, input, torch::kBFloat16, "output");
    check_tensor(act, input, torch::kFloat32, "activations");
    check_tensor(routed, input, torch::kFloat32, "routed outputs");
    check_tensor(xq, input, torch::kChar, "quantized input");
    check_tensor(actq, input, torch::kChar, "quantized activations");
    check_tensor(scales, input, torch::kFloat32, "quantization scales");
    check_tensor(counters, input, torch::kInt32, "barrier counters");

    const c10::DeviceGuard guard(input.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    auto* state = reinterpret_cast<unsigned*>(counters.data_ptr<int>());
    const int phase = phase_base >= 0 ? static_cast<int>(phase_base & 0x3fffffff) : 0;
    if (phase_base < 0) {
        check_hip(hipMemsetAsync(state, 0, 2 * sizeof(unsigned), stream));
    }
    hipLaunchKernelGGL(moe_megakernel, dim3(blocks), dim3(DECODE_BLOCK_SIZE), 0, stream,
        reinterpret_cast<const uint16_t*>(input.data_ptr()), experts.data_ptr<int>(),
        route_weights.data_ptr<float>(),
        reinterpret_cast<const int8_t*>(gate_up.data_ptr()),
        gate_up_scale.data_ptr<float>(),
        reinterpret_cast<const int8_t*>(down.data_ptr()),
        down_scale.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(output.data_ptr()), act.data_ptr<float>(),
        routed.data_ptr<float>(), reinterpret_cast<int8_t*>(xq.data_ptr()),
        reinterpret_cast<int8_t*>(actq.data_ptr()), scales.data_ptr<float>(),
        state, state + 1, static_cast<int>(expert_count), static_cast<int>(routes),
        static_cast<int>(hidden), static_cast<int>(intermediate), static_cast<float>(limit),
        phase);
    check_hip(hipGetLastError());
}

static torch::Tensor router_gemv(
    const torch::Tensor& weight, const torch::Tensor& x,
    const std::optional<torch::Tensor>& out_in = std::nullopt) {
    check_tensor(weight, weight, torch::kBFloat16, "router weight");
    check_tensor(x, weight, torch::kBFloat16, "router input");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) > 0,
        "router weight must be rank-2");
    const auto rows = weight.size(0);
    const auto cols = weight.size(1);
    TORCH_CHECK(cols > 0 && cols <= GEMV_MAX_K && (cols % 8) == 0,
        "router GEMV cols must be a multiple of 8 and <= 8192");
    TORCH_CHECK(x.numel() == cols, "router input shape mismatch");
    if (out_in.has_value()) {
        check_tensor(*out_in, weight, torch::kBFloat16, "router output");
        TORCH_CHECK(out_in->numel() == rows, "router output shape mismatch");
    }
    auto out = out_in.has_value() ? *out_in
        : torch::empty({1, rows}, weight.options());
    const c10::DeviceGuard guard(weight.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    launch_bf16_gemv(
        reinterpret_cast<const uint16_t*>(weight.data_ptr()),
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        static_cast<int>(rows), static_cast<int>(cols), 0, stream);
    check_hip(hipGetLastError());
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor> router_post(
    const torch::Tensor& logits, const torch::Tensor& bias,
    int64_t top_k, double scaling,
    const std::optional<torch::Tensor>& weights_in = std::nullopt,
    const std::optional<torch::Tensor>& indices_in = std::nullopt) {
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous()
        && logits.scalar_type() == torch::kBFloat16, "logits must be contiguous bf16 on DCU");
    TORCH_CHECK(bias.device() == logits.device() && bias.is_contiguous(),
        "bias must be contiguous on the same device");
    const bool bias_is_bf16 = bias.scalar_type() == torch::kBFloat16;
    TORCH_CHECK(bias_is_bf16 || bias.scalar_type() == torch::kFloat32,
        "bias must be bf16 or fp32");
    const auto num_experts = logits.numel();
    TORCH_CHECK(num_experts > 0 && num_experts <= 256, "unsupported router expert count");
    TORCH_CHECK(bias.numel() == num_experts, "router bias size mismatch");
    TORCH_CHECK(top_k > 0 && top_k <= 16, "unsupported router top_k");
    if (weights_in.has_value()) {
        check_tensor(*weights_in, logits, torch::kFloat32, "router weights");
        TORCH_CHECK(weights_in->numel() == top_k, "router weights shape mismatch");
    }
    if (indices_in.has_value()) {
        check_tensor(*indices_in, logits, torch::kInt32, "router indices");
        TORCH_CHECK(indices_in->numel() == top_k, "router indices shape mismatch");
    }
    auto weights = weights_in.has_value() ? *weights_in
        : torch::empty({1, top_k}, logits.options().dtype(torch::kFloat32));
    auto indices = indices_in.has_value() ? *indices_in
        : torch::empty({1, top_k}, logits.options().dtype(torch::kInt32));
    const c10::DeviceGuard guard(logits.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(router_topk_kernel, dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(logits.data_ptr()), bias.data_ptr(),
        bias_is_bf16 ? 1 : 0,
        static_cast<int>(num_experts), static_cast<int>(top_k), static_cast<float>(scaling),
        weights.data_ptr<float>(), indices.data_ptr<int>());
    check_hip(hipGetLastError());
    return {weights, indices};
}

static void shared_expert_decode(
    const torch::Tensor& input, const torch::Tensor& gate_up,
    const torch::Tensor& gate_up_scale, const torch::Tensor& down,
    const torch::Tensor& down_scale, const torch::Tensor& act,
    const torch::Tensor& output, double limit,
    const std::optional<torch::Tensor>& residual_in = std::nullopt) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.size(0) == 1,
        "Shared expert kernel requires one decode token on a DCU");
    const auto hidden = input.size(1);
    TORCH_CHECK(hidden > 0 && hidden <= MAX_HIDDEN_SIZE && hidden % 4 == 0,
        "Unsupported hidden size");
    TORCH_CHECK(gate_up.dim() == 3 && down.dim() == 3, "Expected rank-3 shared weights");
    const auto intermediate = down.size(2);
    TORCH_CHECK(intermediate > 0 && intermediate <= 4096 && intermediate % 4 == 0,
        "Unsupported shared intermediate size");
    TORCH_CHECK(gate_up.size(0) == 1 && gate_up.size(1) == 2 * intermediate
        && gate_up.size(2) == hidden && down.size(0) == 1 && down.size(1) == hidden,
        "Shared expert weight shapes do not match activations");
    TORCH_CHECK(gate_up_scale.numel() == 2 * intermediate && down_scale.numel() == hidden,
        "Invalid shared expert scale sizes");
    TORCH_CHECK(act.numel() == intermediate && output.sizes() == input.sizes(),
        "Invalid shared expert workspace or output size");

    check_tensor(input, input, torch::kBFloat16, "input");
    check_tensor(gate_up, input, torch::kChar, "gate/up int8 weights");
    check_tensor(down, input, torch::kChar, "down int8 weights");
    check_tensor(gate_up_scale, input, torch::kFloat32, "gate/up scales");
    check_tensor(down_scale, input, torch::kFloat32, "down scales");
    check_tensor(act, input, torch::kFloat32, "act workspace");
    check_tensor(output, input, torch::kBFloat16, "output");
    const uint16_t* residual_ptr = nullptr;
    if (residual_in.has_value()) {
        check_tensor(*residual_in, input, torch::kBFloat16, "residual");
        TORCH_CHECK(residual_in->numel() == hidden, "residual shape mismatch");
        residual_ptr = reinterpret_cast<const uint16_t*>(residual_in->data_ptr());
    }

    const c10::DeviceGuard guard(input.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(shared_expert_gemm1_kernel,
        dim3((intermediate + SHARED_WAVES - 1) / SHARED_WAVES), dim3(SHARED_BLOCK_SIZE), 0, stream,
        reinterpret_cast<const uint16_t*>(input.data_ptr()),
        reinterpret_cast<const int8_t*>(gate_up.data_ptr()),
        gate_up_scale.data_ptr<float>(), act.data_ptr<float>(),
        static_cast<int>(hidden), static_cast<int>(intermediate),
        static_cast<float>(limit));
    hipLaunchKernelGGL(shared_expert_gemm2_kernel,
        dim3((hidden + SHARED_WAVES - 1) / SHARED_WAVES), dim3(SHARED_BLOCK_SIZE), 0, stream,
        act.data_ptr<float>(),
        reinterpret_cast<const int8_t*>(down.data_ptr()),
        down_scale.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(output.data_ptr()),
        static_cast<int>(hidden), static_cast<int>(intermediate),
        residual_ptr);
    check_hip(hipGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("decode_grid_size", &decode_grid_size);
    module.def("decode_grid_limit", &decode_grid_limit);
    module.def("moe_decode", &moe_decode);
    module.def("shared_expert_decode", &shared_expert_decode,
        pybind11::arg("input"), pybind11::arg("gate_up"), pybind11::arg("gate_up_scale"),
        pybind11::arg("down"), pybind11::arg("down_scale"), pybind11::arg("act"),
        pybind11::arg("output"), pybind11::arg("limit"),
        pybind11::arg("residual") = pybind11::none());
    module.def("router_gemv", &router_gemv,
        pybind11::arg("weight"), pybind11::arg("x"),
        pybind11::arg("out") = pybind11::none());
    module.def("router_post", &router_post,
        pybind11::arg("logits"), pybind11::arg("bias"),
        pybind11::arg("top_k"), pybind11::arg("scaling"),
        pybind11::arg("weights_out") = pybind11::none(),
        pybind11::arg("indices_out") = pybind11::none());
}
