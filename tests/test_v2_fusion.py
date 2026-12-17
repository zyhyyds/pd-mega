"""Single-DCU regression for compressor window aggregation and launch size."""

import unittest

import torch

from probe.hip_extension import load_extension


class CompressorKernelTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires a gfx936 DCU")
    def test_window_aggregation_matches_bf16_reference(self):
        device = torch.device("cuda:0")
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx936":
            self.skipTest("requires a gfx936 DCU")
        extension = load_extension(
            "pd_v4_attention_decode", "bindings_attn.hip", "v4_attention_decode.hip",
            "bf16_gemv.hip", "v4_compressor_decode.hip",
        )
        rng = torch.Generator().manual_seed(17)
        eps = 1e-6
        for rank, width, overlap in ((128, 512, False), (4, 512, True), (4, 128, True)):
            with self.subTest(rank=rank, width=width, overlap=overlap):
                stride, offset = (2 * width, width) if overlap else (width, 0)
                kv = torch.randn((rank, stride), generator=rng).to(device, torch.bfloat16)
                gate = torch.randn((rank, stride), generator=rng).to(device)
                weight = torch.rand(width, generator=rng).to(device)
                cos = torch.ones(32, dtype=torch.bfloat16, device=device)
                sin = torch.zeros_like(cos)
                current_kv, current_gate = kv[:, offset:], gate[:, offset:]
                prior_kv = kv[:, :width].contiguous() if overlap else None
                prior_gate = gate[:, :width].contiguous() if overlap else None
                if overlap:
                    current_kv = torch.cat((prior_kv, current_kv))
                    current_gate = torch.cat((prior_gate, current_gate))
                pooled = (current_kv * current_gate.softmax(dim=0).to(kv.dtype)).sum(dim=0).float()
                expected = (pooled * torch.rsqrt(pooled.square().mean() + eps) * weight).to(kv.dtype)

                actual = extension.compress_window(
                    kv, gate, prior_kv, prior_gate, weight, cos, sin,
                    rank, width, int(overlap), stride, offset, stride, offset, eps,
                ).flatten()
                error = (actual.float() - expected.float()).abs().mean()
                self.assertTrue(torch.isfinite(actual).all())
                self.assertLess(error.item() / expected.float().abs().mean().item(), 0.004)


if __name__ == "__main__":
    unittest.main()
