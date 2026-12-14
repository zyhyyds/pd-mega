"""D 端引擎：continuous batching + Megakernel 单 launch decode。"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import SystemConfig
from .kv_store import KVStore
from .megakernel import KernelHooks, Megakernel, MegakernelConfig
from .model import ModelAdapter
from .types import Request, StepResult


@dataclass
class DecodeEngine:
    cfg: SystemConfig
    kv: KVStore
    model: ModelAdapter
    mk: Megakernel
    step_count: Dict[str, int] = field(default_factory=dict)

    def decode_step(self, req: Request, kv_handle: Optional[int], p_kv: KVStore) -> StepResult:
        """一次 decode step：pull KV → route → megakernel launch。

        骨架阶段不执行 GPU 计算：KV.pull 返回引用，KernelHooks 为空。
        """
        if kv_handle is not None:
            self.kv.pull(kv_handle, p_kv)

        route = self.model.route(req)
        metrics = self.mk.launch(route)

        n = self.step_count.get(req.rid, 0) + 1
        self.step_count[req.rid] = n

        # 只有注入了非空 hook 才算实际 launch；否则为 0
        has_kernel = any(v is not None for v in vars(self.mk.hooks).values())
        return StepResult(
            token=n,
            latency_ms=0.0,  # 待 kernel 实现后由真实计时填充
            n_launches=1 if has_kernel else 0,
        )

    def stats(self) -> Dict[str, object]:
        return {
            "steps": sum(self.step_count.values()),
            "requests": len(self.step_count),
            "mk_launches": self.mk.n_launches,
            "kv": self.kv.stats(),
        }
