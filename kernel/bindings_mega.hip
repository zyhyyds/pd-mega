#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>
#include "moe_megakernel.hip"

static void check_hip(hipError_t status) {
    TORCH_CHECK(status == hipSuccess, hipGetErrorString(status));
}

static int decode_grid_size(const torch::Tensor& input) {
    const c10::DeviceGuard guard(input.device());
    int blocks_per_cu = 0;
    int cu_count = 0;
    check_hip(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_cu, moe_megakernel, DECODE_BLOCK_SIZE, 0));
    check_hip(hipDeviceGetAttribute(
        &cu_count, hipDeviceAttributeMultiprocessorCount, input.get_device()));
    const int blocks = std::min(128, blocks_per_cu * cu_count);
    TORCH_CHECK(blocks > 0, "Megakernel cannot establish a resident grid");
    return blocks;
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
    const torch::Tensor& counters, int blocks, double limit) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.size(0) == 1,
        "Megakernel requires one decode token on a DCU");
    const auto hidden = input.size(1);
    TORCH_CHECK(hidden > 0 && hidden <= MAX_HIDDEN_SIZE, "Unsupported hidden size");
    TORCH_CHECK(gate_up.dim() == 3 && down.dim() == 3, "Expected rank-3 expert weights");
    const auto expert_count = gate_up.size(0);
    const auto intermediate = down.size(2);
    const auto routes = experts.numel();
    TORCH_CHECK(expert_count > 0 && intermediate > 0 && routes > 0,
        "Expected non-empty weights and routes");
    TORCH_CHECK(gate_up.size(1) == 2 * intermediate && gate_up.size(2) == hidden
        && down.size(0) == expert_count && down.size(1) == hidden,
        "Expert weight shapes do not match activations");
    TORCH_CHECK(gate_up_scale.numel() == expert_count * 2 * intermediate
        && down_scale.numel() == expert_count * hidden, "Invalid expert scale sizes");
    TORCH_CHECK(route_weights.numel() == routes && output.sizes() == input.sizes()
        && act.numel() == routes * intermediate && routed.numel() == routes * hidden
        && counters.numel() == 2, "Invalid route or workspace sizes");
    TORCH_CHECK(blocks > 0 && blocks <= 128, "Invalid Megakernel grid size");

    check_tensor(input, input, torch::kBFloat16, "input");
    check_tensor(experts, input, torch::kInt32, "experts");
    check_tensor(route_weights, input, torch::kFloat32, "route weights");
    check_tensor(gate_up, input, torch::kUInt8, "gate/up weights");
    check_tensor(down, input, torch::kUInt8, "down weights");
    check_tensor(gate_up_scale, input, torch::kFloat32, "gate/up scales");
    check_tensor(down_scale, input, torch::kFloat32, "down scales");
    check_tensor(output, input, torch::kBFloat16, "output");
    check_tensor(act, input, torch::kFloat32, "activations");
    check_tensor(routed, input, torch::kFloat32, "routed outputs");
    check_tensor(counters, input, torch::kInt32, "barrier counters");

    const c10::DeviceGuard guard(input.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    auto* state = reinterpret_cast<unsigned*>(counters.data_ptr<int>());
    check_hip(hipMemsetAsync(state, 0, 2 * sizeof(unsigned), stream));
    hipLaunchKernelGGL(moe_megakernel, dim3(blocks), dim3(DECODE_BLOCK_SIZE), 0, stream,
        reinterpret_cast<const uint16_t*>(input.data_ptr()), experts.data_ptr<int>(),
        route_weights.data_ptr<float>(), gate_up.data_ptr<uint8_t>(), gate_up_scale.data_ptr<float>(),
        down.data_ptr<uint8_t>(), down_scale.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(output.data_ptr()), act.data_ptr<float>(), routed.data_ptr<float>(),
        state, state + 1, static_cast<int>(expert_count), static_cast<int>(routes),
        static_cast<int>(hidden), static_cast<int>(intermediate), static_cast<float>(limit));
    check_hip(hipGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("decode_grid_size", &decode_grid_size);
    module.def("moe_decode", &moe_decode);
}
