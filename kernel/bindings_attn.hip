// bindings_attn.hip — pybind entries for v4_attention_decode.hip
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>
#include <optional>
#include <tuple>
#include "v4_attention_decode.hip"
#include "bf16_gemv.hip"
#include "v4_compressor_decode.hip"

static void check_attn_hip(hipError_t status) {
    TORCH_CHECK(status == hipSuccess, hipGetErrorString(status));
}

static void check_attn_tensor(
    const torch::Tensor& tensor, const torch::Tensor& ref,
    at::ScalarType dtype, const char* name) {
    TORCH_CHECK(tensor.device() == ref.device() && tensor.is_contiguous()
        && tensor.scalar_type() == dtype, name, " must be contiguous with expected dtype/device");
}

std::tuple<torch::Tensor, torch::Tensor> qkv_norm_rope(
    const torch::Tensor& q_in, const torch::Tensor& kv_in,
    const torch::Tensor& kv_weight, const torch::Tensor& cos_buf,
    const torch::Tensor& sin_buf, int64_t heads, double eps) {
    TORCH_CHECK(heads > 0 && heads <= 255, "invalid head count");
    check_attn_tensor(q_in, q_in, torch::kBFloat16, "q_in");
    check_attn_tensor(kv_in, q_in, torch::kBFloat16, "kv_in");
    check_attn_tensor(kv_weight, q_in, torch::kFloat32, "kv_weight");
    check_attn_tensor(cos_buf, q_in, torch::kBFloat16, "cos");
    check_attn_tensor(sin_buf, q_in, torch::kBFloat16, "sin");
    TORCH_CHECK(q_in.numel() == heads * ATTN_HEAD_DIM, "q_in shape mismatch");
    TORCH_CHECK(kv_in.numel() == ATTN_HEAD_DIM, "kv_in shape mismatch");
    TORCH_CHECK(kv_weight.numel() == ATTN_HEAD_DIM, "kv_weight shape mismatch");
    TORCH_CHECK(cos_buf.numel() == ATTN_ROPE_PAIRS && sin_buf.numel() == ATTN_ROPE_PAIRS,
        "cos/sin shape mismatch");

    auto q_out = torch::empty({heads, ATTN_HEAD_DIM}, q_in.options());
    auto kv_out = torch::empty({ATTN_HEAD_DIM}, q_in.options());
    const c10::DeviceGuard guard(q_in.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(qkv_norm_rope_kernel,
        dim3(static_cast<unsigned>(heads + 1)), dim3(ATTN_WAVE_SIZE), 0, stream,
        reinterpret_cast<const uint16_t*>(q_in.data_ptr()),
        reinterpret_cast<const uint16_t*>(kv_in.data_ptr()),
        kv_weight.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(cos_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(sin_buf.data_ptr()),
        reinterpret_cast<uint16_t*>(q_out.data_ptr()),
        reinterpret_cast<uint16_t*>(kv_out.data_ptr()),
        static_cast<int>(heads), static_cast<float>(eps));
    check_attn_hip(hipGetLastError());
    return {q_out, kv_out};
}

torch::Tensor attention_decode(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const std::optional<torch::Tensor>& mask, const torch::Tensor& sinks,
    const std::optional<torch::Tensor>& out_cos,
    const std::optional<torch::Tensor>& out_sin,
    bool conjugate_rope,
    int64_t heads, int64_t head_dim, int64_t seq_len, double scale) {
    TORCH_CHECK(head_dim == ATTN_HEAD_DIM, "attention kernel expects head_dim=512");
    TORCH_CHECK(heads > 0 && heads <= 256, "invalid head count");
    TORCH_CHECK(seq_len >= 0, "invalid sequence length");

    check_attn_tensor(q, q, torch::kBFloat16, "q");
    check_attn_tensor(k, q, torch::kBFloat16, "k");
    check_attn_tensor(v, q, torch::kBFloat16, "v");
    check_attn_tensor(sinks, q, torch::kFloat32, "sinks");
    TORCH_CHECK(q.numel() == heads * head_dim, "q shape mismatch");
    TORCH_CHECK(k.numel() == seq_len * head_dim, "k shape mismatch");
    TORCH_CHECK(v.numel() == seq_len * head_dim, "v shape mismatch");
    TORCH_CHECK(sinks.numel() == heads, "sinks shape mismatch");

    const void* mask_ptr = nullptr;
    int mask_is_f32 = 0;
    if (mask.has_value()) {
        const auto& m = *mask;
        TORCH_CHECK(m.device() == q.device() && m.is_contiguous() && m.numel() == seq_len,
            "mask must be contiguous with seq_len elements on the same device");
        if (m.scalar_type() == torch::kFloat32) {
            mask_is_f32 = 1;
        } else {
            TORCH_CHECK(m.scalar_type() == torch::kBFloat16, "mask must be bf16 or f32");
        }
        mask_ptr = m.data_ptr();
    }

    const void* cos_ptr = nullptr;
    const void* sin_ptr = nullptr;
    if (out_cos.has_value() || out_sin.has_value()) {
        TORCH_CHECK(out_cos.has_value() && out_sin.has_value(),
            "out_cos and out_sin must be provided together");
        check_attn_tensor(*out_cos, q, torch::kBFloat16, "out_cos");
        check_attn_tensor(*out_sin, q, torch::kBFloat16, "out_sin");
        TORCH_CHECK(out_cos->numel() == ATTN_ROPE_PAIRS && out_sin->numel() == ATTN_ROPE_PAIRS,
            "out_cos/out_sin shape mismatch");
        cos_ptr = out_cos->data_ptr();
        sin_ptr = out_sin->data_ptr();
    }

    auto out = torch::empty({1, 1, heads, head_dim}, q.options());
    const c10::DeviceGuard guard(q.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(attention_decode_kernel, dim3(static_cast<unsigned>(heads)),
        dim3(ATTN_WAVE_SIZE), 0, stream,
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        reinterpret_cast<const uint16_t*>(k.data_ptr()),
        reinterpret_cast<const uint16_t*>(v.data_ptr()),
        mask_ptr, mask_is_f32, sinks.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        reinterpret_cast<const uint16_t*>(cos_ptr),
        reinterpret_cast<const uint16_t*>(sin_ptr),
        conjugate_rope ? 1 : 0,
        static_cast<int>(heads), static_cast<int>(seq_len), static_cast<float>(scale));
    check_attn_hip(hipGetLastError());
    return out;
}


torch::Tensor gemv_bf16(
    const torch::Tensor& weight, const torch::Tensor& x,
    int64_t rows, int64_t cols, int64_t rows_per_group) {
    check_attn_tensor(weight, weight, torch::kBFloat16, "weight");
    check_attn_tensor(x, weight, torch::kBFloat16, "x");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == rows && weight.size(1) == cols,
        "weight shape mismatch");
    TORCH_CHECK(cols > 0 && cols <= GEMV_MAX_K && (cols % 8) == 0,
        "GEMV cols must be a multiple of 8 and <= 8192");
    TORCH_CHECK(rows > 0, "invalid rows");
    int64_t groups = 1;
    if (rows_per_group > 0) {
        TORCH_CHECK(rows % rows_per_group == 0 && rows_per_group % GEMV_WAVES_PER_BLOCK == 0,
            "rows_per_group must divide rows and be a multiple of 4");
        groups = rows / rows_per_group;
    }
    TORCH_CHECK(x.numel() == groups * cols, "x shape mismatch");
    auto y = torch::empty({rows}, weight.options());
    const c10::DeviceGuard guard(weight.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    const int grid = static_cast<int>((rows + GEMV_WAVES_PER_BLOCK - 1) / GEMV_WAVES_PER_BLOCK);
    hipLaunchKernelGGL(bf16_gemv_kernel, dim3(grid), dim3(GEMV_BLOCK_SIZE), 0, stream,
        reinterpret_cast<const uint16_t*>(weight.data_ptr()),
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<uint16_t*>(y.data_ptr()),
        static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(rows_per_group));
    check_attn_hip(hipGetLastError());
    return y;
}

torch::Tensor compress_window(
    const torch::Tensor& cur_kv, const torch::Tensor& cur_gate,
    const std::optional<torch::Tensor>& prior_kv,
    const std::optional<torch::Tensor>& prior_gate,
    const torch::Tensor& norm_weight, const torch::Tensor& cos_buf,
    const torch::Tensor& sin_buf,
    int64_t rank, int64_t head_dim, int64_t overlap,
    int64_t kv_row_stride, int64_t kv_col_offset,
    int64_t gate_row_stride, int64_t gate_col_offset, double eps) {
    check_attn_tensor(cur_kv, cur_kv, torch::kBFloat16, "cur_kv");
    TORCH_CHECK(cur_gate.device() == cur_kv.device() && cur_gate.is_contiguous()
        && (cur_gate.scalar_type() == torch::kFloat32 || cur_gate.scalar_type() == torch::kBFloat16),
        "cur_gate must be contiguous bf16/f32 on same device");
    check_attn_tensor(norm_weight, cur_kv, torch::kFloat32, "norm_weight");
    check_attn_tensor(cos_buf, cur_kv, torch::kBFloat16, "cos");
    check_attn_tensor(sin_buf, cur_kv, torch::kBFloat16, "sin");
    TORCH_CHECK(rank > 0 && (head_dim == 128 || head_dim == 512), "invalid compressor window shape");
    TORCH_CHECK(overlap == 0 || overlap == 1, "invalid overlap flag");
    TORCH_CHECK(kv_row_stride >= 0 && kv_col_offset >= 0
        && gate_row_stride >= 0 && gate_col_offset >= 0, "invalid stride/offset");
    TORCH_CHECK(cur_kv.numel() >= (rank - 1) * kv_row_stride + kv_col_offset + head_dim,
        "cur_kv range mismatch");
    TORCH_CHECK(cur_gate.numel() >= (rank - 1) * gate_row_stride + gate_col_offset + head_dim,
        "cur_gate range mismatch");
    TORCH_CHECK(norm_weight.numel() == head_dim, "norm_weight shape mismatch");
    TORCH_CHECK(cos_buf.numel() == COMP_ROPE_PAIRS && sin_buf.numel() == COMP_ROPE_PAIRS,
        "cos/sin shape mismatch");

    TORCH_CHECK(prior_kv.has_value() == prior_gate.has_value(),
        "prior_kv and prior_gate must be provided together");
    const uint16_t* prior_kv_ptr = nullptr;
    const void* prior_gate_ptr = nullptr;
    int prior_gate_is_f32 = 0;
    if (prior_kv.has_value()) {
        const auto& pk = *prior_kv;
        const auto& pg = *prior_gate;
        check_attn_tensor(pk, cur_kv, torch::kBFloat16, "prior_kv");
        TORCH_CHECK(pg.device() == cur_kv.device() && pg.is_contiguous()
            && (pg.scalar_type() == torch::kFloat32 || pg.scalar_type() == torch::kBFloat16),
            "prior_gate must be contiguous bf16/f32 on same device");
        TORCH_CHECK(pk.numel() == rank * head_dim && pg.numel() == rank * head_dim,
            "prior shape mismatch");
        prior_kv_ptr = reinterpret_cast<const uint16_t*>(pk.data_ptr());
        prior_gate_ptr = pg.data_ptr();
        prior_gate_is_f32 = pg.scalar_type() == torch::kFloat32 ? 1 : 0;
    }

    auto out = torch::empty({1, 1, head_dim}, cur_kv.options());
    const c10::DeviceGuard guard(cur_kv.device());
    const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    const unsigned threads = head_dim < COMP_BLOCK_SIZE ? head_dim : COMP_BLOCK_SIZE;
    hipLaunchKernelGGL(compress_window_kernel, dim3(1), dim3(threads), 0, stream,
        reinterpret_cast<const uint16_t*>(cur_kv.data_ptr()),
        static_cast<int>(kv_row_stride), static_cast<int>(kv_col_offset),
        cur_gate.data_ptr(), cur_gate.scalar_type() == torch::kFloat32 ? 1 : 0,
        static_cast<int>(gate_row_stride), static_cast<int>(gate_col_offset),
        prior_kv_ptr, prior_gate_ptr, prior_gate_is_f32,
        norm_weight.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(cos_buf.data_ptr()),
        reinterpret_cast<const uint16_t*>(sin_buf.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        static_cast<int>(rank), static_cast<int>(head_dim), static_cast<int>(overlap),
        static_cast<float>(eps));
    check_attn_hip(hipGetLastError());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("qkv_norm_rope", &qkv_norm_rope);
    module.def("attention_decode", &attention_decode);
    module.def("gemv_bf16", &gemv_bf16);
    module.def("compress_window", &compress_window);
}
