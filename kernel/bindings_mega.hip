// bindings_mega.hip — moe_megakernel.hip 的 pybind 入口（一行调用，无新算法）
#include <torch/extension.h>
#include "/home/mega kernel/pd-mega/kernel/moe_megakernel.hip"

void moe_megakernel_stage(
    torch::Tensor X, torch::Tensor eidx, torch::Tensor topk_w,
    torch::Tensor W12, torch::Tensor scale12,
    torch::Tensor Wout, torch::Tensor scale_wout,
    torch::Tensor subtbl, torch::Tensor out,
    torch::Tensor hist, torch::Tensor eoff, torch::Tensor cursor,
    torch::Tensor sorted_tok, torch::Tensor route_w, torch::Tensor inv_pos,
    torch::Tensor act, torch::Tensor rout,
    torch::Tensor bcnt, torch::Tensor bgen,
    int64_t E, int64_t R, int64_t H, int64_t I, int64_t K, int64_t T)
{
    hipSetDevice(X.device().index());
    CK(hipMemset(bcnt.data_ptr(), 0, 4));
    CK(hipMemset(bgen.data_ptr(), 0, 4));
    moe_megakernel<<<128, 256>>>(
        (const uint16_t*)X.data_ptr(), eidx.data_ptr<int>(), topk_w.data_ptr<float>(),
        W12.data_ptr<unsigned char>(), scale12.data_ptr<float>(),
        Wout.data_ptr<unsigned char>(), scale_wout.data_ptr<float>(),
        (const uint16_t*)subtbl.data_ptr(), (uint16_t*)out.data_ptr(),
        hist.data_ptr<int>(), eoff.data_ptr<int>(), cursor.data_ptr<int>(),
        sorted_tok.data_ptr<int>(), route_w.data_ptr<float>(), inv_pos.data_ptr<int>(),
        act.data_ptr<float>(), rout.data_ptr<float>(),
        (unsigned*)bcnt.data_ptr(), (unsigned*)bgen.data_ptr(),
        (int)E, (int)R, (int)H, (int)I, (int)K, (int)T);
    CK(hipDeviceSynchronize());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("moe_megakernel_stage", &moe_megakernel_stage);
}
