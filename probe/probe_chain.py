"""综合探针：绕过显存误判，追踪实际 KV cache 写入路径。"""
import functools
import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_PLUGINS", "vllm_hcu")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "2")

import torch  # noqa: E402

MODEL = "/root/llm-models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
LOG = []


def log(msg):
    if len(LOG) < 40:
        LOG.append(msg)


def patch():
    # 1) 绕过显存快照误判
    from vllm.utils.mem_utils import MemorySnapshot
    orig = MemorySnapshot.measure
    def m(self):
        orig(self)
        total = self.total_memory or 68702699520
        self.free_memory = int(20e9)  # 20 GiB, enough for weights+small KV
        self.cuda_memory = total - self.free_memory
        self.non_torch_memory = max(0, self.cuda_memory - self.torch_memory)
    MemorySnapshot.measure = m

    # 2) 检查 Qwen2Attention 用的 attn 类
    import vllm.model_executor.models.qwen2 as qwen2
    @functools.wraps(qwen2.Qwen2Attention.forward)
    def qa_fwd(self, *a, **kw):
        if len(LOG) < 3:
            log(f"Qwen2Attention.attn class = {type(self.attn).__name__}")
        return qwen2.Qwen2Attention.__dict__['_orig_fwd'](self, *a, **kw) if False else _orig_qa(self, *a, **kw)
    _orig_qa = qwen2.Qwen2Attention.forward
    qwen2.Qwen2Attention.forward = qa_fwd

    # 3) patch rocm_attn 的 do_kv_cache_update
    import vllm.v1.attention.backends.rocm_attn as ra
    @functools.wraps(ra.RocmAttentionImpl.do_kv_cache_update)
    def dkcu(self, layer, key, value, kv_cache, slot_mapping):
        log(f"ROCM_ATTN do_kv_cache_update: key={tuple(key.shape)} "
            f"kv_cache={tuple(kv_cache.shape)} slot={tuple(slot_mapping.shape)}")
        out = _orig_dkcu(self, layer, key, value, kv_cache, slot_mapping)
        log(f"  after write: kv_cache nonzero={(kv_cache!=0).sum().item()}")
        return out
    _orig_dkcu = ra.RocmAttentionImpl.do_kv_cache_update
    ra.RocmAttentionImpl.do_kv_cache_update = dkcu

    # 4) patch Triton writer 在 rocm_attn 模块的引用
    @functools.wraps(ra.triton_reshape_and_cache_flash)
    def tw(key, value, kc, vc, sm, *a, **kw):
        log(f"  Triton writer: kc={tuple(kc.shape)} ndim={kc.ndim} "
            f"stride={kc.stride()} vc={tuple(vc.shape)} "
            f"k_hasnan={bool(torch.isnan(key).any())} v_hasnan={bool(torch.isnan(value).any())} "
            f"k_scale={a[0] if a else 'NA'} (type {type(a[0]).__name__ if a else 'NA'})")
        before = int((kc != 0).sum().item())
        out = _orig_tw(key, value, kc, vc, sm, *a, **kw)
        after = int((kc != 0).sum().item())
        knan = int(torch.isnan(kc).sum().item())
        vnan = int(torch.isnan(vc).sum().item())
        log(f"    kc nonzero {before} -> {after} (+{after-before}); "
            f"kc_nan={knan} vc_nan={vnan}; kc_absmax={kc[~torch.isnan(kc)].abs().max().item() if knan<kc.numel() else 'ALLNAN'}")
        return out
    _orig_tw = ra.triton_reshape_and_cache_flash
    ra.triton_reshape_and_cache_flash = tw

    # 5) patch PagedAttention.write_to_paged_cache
    from vllm.v1.attention.ops.paged_attn import PagedAttention
    @functools.wraps(PagedAttention.write_to_paged_cache)
    def wtpc(key, value, kc, vc, sm, *a, **kw):
        log(f"  C++ writer: kc={tuple(kc.shape)} vc={tuple(vc.shape)}")
        return _orig_wtpc(key, value, kc, vc, sm, *a, **kw)
    _orig_wtpc = PagedAttention.write_to_paged_cache
    PagedAttention.write_to_paged_cache = staticmethod(wtpc)

    # 强制覆盖 rocm_attn 模块内的 has_native 引用为 False
    ra.has_native_kv_cache_layout = lambda *a, **kw: False
    log(f"forced ra.has_native_kv_cache_layout = {ra.has_native_kv_cache_layout}")


def main():
    patch()
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=256,
              gpu_memory_utilization=0.28, enforce_eager=True,
              enable_prefix_caching=False, disable_log_stats=True)
    print("=== 推理 ===", flush=True)
    out = llm.generate(["The capital of France is"],
                       SamplingParams(temperature=0, max_tokens=4))
    print("=== 日志 ===")
    for l in LOG:
        print(l)
    print("=== 输出 ===", repr(out[0].outputs[0].text[:100]))
    try:
        ec = llm.llm_engine.engine_core.engine_core
        mr = ec.model_executor.driver_worker.worker.model_runner
        for i,c in enumerate(mr.kv_caches[:3]):
            print(f"final kv_cache[{i}]: nonzero={(c!=0).sum().item()} absmax={c.abs().max().item():.6g}")
    except Exception as e:
        print("final check ERR", e)


if __name__ == "__main__":
    main()
