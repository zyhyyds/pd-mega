"""vLLM DCU 数值探针：同进程运行，逐层检查输出是否全 0 / NaN。

用法: python3 probe_vllm_nan.py [model_path]
"""
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_PLUGINS", "vllm_hcu")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "6")

import functools
import torch  # noqa: E402


def wrap(fn, tag_getter):
    @functools.wraps(fn)
    def fwd(self, *a, **kw):
        out = fn(self, *a, **kw)
        try:
            check(tag_getter(self), out)
        except Exception:
            pass
        return out
    return fwd

MODEL = sys.argv[1] if len(sys.argv) > 1 else \
    "/root/llm-models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

seen = []
BAD = []


def check(tag, t):
    if not isinstance(t, torch.Tensor):
        return t
    if torch.isnan(t).any():
        BAD.append((tag, "NAN"))
        seen.append(f"[NAN ] {tag} shape={tuple(t.shape)}")
    elif t.numel() and t.abs().max().item() == 0.0:
        BAD.append((tag, "ZERO"))
        seen.append(f"[ZERO] {tag} shape={tuple(t.shape)}")
    elif t.numel() and not torch.isfinite(t).all():
        BAD.append((tag, "INF"))
        seen.append(f"[INF ] {tag} shape={tuple(t.shape)}")
    return t


def patch():
    import vllm.model_executor.models.qwen2 as qwen2
    import vllm.model_executor.layers.linear as lin
    import vllm.model_executor.layers.vocab_parallel_embedding as emb

    # 1) Embedding
    emb.VocabParallelEmbedding.forward = wrap(
        emb.VocabParallelEmbedding.forward, lambda self: "embed_tokens")

    # 2) Linear 层（gemm 输出）
    for cname in ("ReplicatedLinear", "ColumnParallelLinear",
                  "MergedColumnParallelLinear", "QKVParallelLinear",
                  "RowParallelLinear"):
        cls = getattr(lin, cname, None)
        if cls is None:
            continue
        cls.forward = wrap(
            cls.forward,
            lambda self, c=cname: f"{c}[{type(self.quant_method).__name__}]")

    # 3) RMSNorm
    import vllm.model_executor.layers.layernorm as ln
    for cname in ("RMSNorm", "RMSNormGated"):
        cls = getattr(ln, cname, None)
        if cls is None:
            continue
        cls.forward = wrap(cls.forward, lambda self, c=cname: c)

    # 4) Attention / DecoderLayer 输出（用 wraps 保留签名以过 torch.compile 校验）
    qwen2.Qwen2Attention.forward = wrap(
        qwen2.Qwen2Attention.forward, lambda self: "Qwen2Attention")
    qwen2.Qwen2DecoderLayer.forward = wrap(
        qwen2.Qwen2DecoderLayer.forward, lambda self: "DecoderLayer")
    qwen2.Qwen2Model.forward = wrap(
        qwen2.Qwen2Model.forward, lambda self: "Qwen2Model")


def main():
    patch()
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=1024,
              gpu_memory_utilization=0.30, enforce_eager=True,
              enable_prefix_caching=False, disable_log_stats=True)
    print("\n=== 探针检查完成，开始推理 ===", flush=True)
    out = llm.generate(["The capital of France is"], SamplingParams(
        temperature=0, max_tokens=8, logprobs=3))
    print("\n=== 探针结果汇总 ===")
    if not seen:
        print("没有任何层出现 NaN/Zero/Inf")
    else:
        # 只打印前 40 条 + 统计
        for line in seen[:40]:
            print(line)
        print(f"... 共 {len(seen)} 条")
    from collections import Counter
    print("按 tag 统计:", Counter(t for t, _ in BAD).most_common(12))

    # --- KV cache 内容检查 ---
    print("\n=== KV cache 检查 ===")
    try:
        ec = llm.llm_engine.engine_core.engine_core
        mr = ec.model_executor.driver_worker.worker.model_runner
        caches = mr.kv_caches
        for i, c in enumerate(caches):
            z = (c.numel() and c.abs().max().item() == 0.0)
            n = bool(torch.isnan(c).any())
            print(f"  kv_cache[{i}] shape={tuple(c.shape)} dtype={c.dtype} "
                  f"全零={z} 含NaN={n} absmax={c.abs().max().item():.6g}")
    except Exception as e:
        print("  KV cache 访问失败:", type(e).__name__, e)
    print("\n=== 输出 ===")
    for o in out:
        print(repr(o.outputs[0].text[:200]))
        if o.outputs[0].logprobs:
            print("logprobs[0]:", list(o.outputs[0].logprobs[0].items())[:3])


if __name__ == "__main__":
    main()
