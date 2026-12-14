"""P 端引擎：chunked prefill，不做 megakernel。"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import SystemConfig
from .kv_store import KVStore
from .model import ModelAdapter
from .types import KVBlock, Request, StepResult


@dataclass
class PrefillEngine:
    cfg: SystemConfig
    kv: KVStore
    model: ModelAdapter
    completed: Dict[str, int] = field(default_factory=dict)

    def prefill(self, req: Request) -> StepResult:
        """chunked prefill：按 chunk 处理 prompt，产出 KV blocks 与首 token。

        注意：本骨架不执行任何 GPU 计算。
        n_launches 返回 0 表示"未执行 kernel"，不是真实 launch 数。
        设计假设下的预计 launch 数请用 estimated_launches() 查询。
        """
        chunk = self.cfg.sched.kv_block_size * 8  # 设计假设
        pos = 0
        last_block: Optional[KVBlock] = None
        while pos < req.prompt_len:
            n = min(chunk, req.prompt_len - pos)
            # 待实现：attention + grouped GEMM，逐层写 KV
            for layer in range(self.model.spec.n_layers):
                last_block = self.kv.allocate(req, layer, n)
            pos += n

        self.completed[req.rid] = req.prompt_len
        # 待实现：首个 token 由 prefill logits 采样得到
        return StepResult(
            token=0,
            latency_ms=0.0,  # 未执行计算，不报告时延
            n_launches=0,    # 未执行 kernel，不报告 launch 数
        )

    def estimated_launches(self, req: Request) -> int:
        """设计假设下的预计 launch 数（非实测）。"""
        chunks = (req.prompt_len + self.cfg.sched.kv_block_size * 8 - 1) // (
            self.cfg.sched.kv_block_size * 8
        )
        return chunks * self.model.spec.n_layers * 2  # attn + ffn 各一次

    def kv_handle(self, req_id: str, layer: int = 0) -> Optional[int]:
        return self.kv.get_handle(req_id, layer)

    def stats(self) -> Dict[str, object]:
        return {"completed": len(self.completed), "kv": self.kv.stats()}
