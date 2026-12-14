"""模型适配层：把 DeepSeek 类（MLA）与 GLM 类（GQA）差异封装为接口。"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import ModelSpec
from .types import KVBlock, Request, RouteMeta


@dataclass
class ModelAdapter:
    spec: ModelSpec

    def route(self, req: Request) -> RouteMeta:
        """路由：按模型 experts/top_k 生成元数据。真实实现读模型 router 输出。"""
        # 设计假设：均匀分配到 top_k 个专家
        n = min(self.spec.top_k, self.spec.n_experts)
        offsets = [i * 1 for i in range(n + 1)]
        return RouteMeta(
            expert_offsets=offsets,
            token_ids=[0],
            route_weights=[1.0 / n] * n,
            n_experts=self.spec.n_experts,
            top_k=self.spec.top_k,
        )

    def kv_layout(self, seq_len: int) -> Dict[str, int]:
        """返回 KV layout 参数。两类模型差异在此封装。"""
        if self.spec.kv_type == "mla":
            # MLA：缓存潜向量 + RoPE 分量
            return {
                "latent_dim": 512,
                "rope_dim": 64,
                "n_heads": self.spec.kv_heads,
                "bytes_per_token": 512 + 64,
            }
        # GQA：少 KV 头
        return {
            "latent_dim": 0,
            "rope_dim": 0,
            "n_heads": self.spec.kv_heads,
            "head_dim": 128,
            "bytes_per_token": self.spec.kv_heads * 128,
        }

    def quant_config(self) -> Dict[str, str]:
        """量化配置。"""
        q = self.spec.quant
        if q == "fp8":
            return {"act": "1x128", "weight": "128x128", "dtype": "e4m3", "promote": "fp32"}
        if q == "int8":
            return {"act": "channel", "weight": "channel", "dtype": "int8", "promote": "fp32"}
        return {"act": "bf16", "weight": "bf16", "dtype": "bf16", "promote": "fp32"}

    def moe_shape(self) -> Tuple[int, int, int]:
        return (self.spec.n_experts, self.spec.hidden, self.spec.moe_inter)

    def name(self) -> str:
        return self.spec.name
