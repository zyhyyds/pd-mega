"""服务入口：串起调度、P 端、D 端与 KV 交接。"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import SystemConfig
from .decode import DecodeEngine
from .kv_store import KVStore
from .megakernel import KernelHooks, Megakernel, MegakernelConfig
from .model import ModelAdapter
from .prefill import PrefillEngine
from .scheduler import Scheduler
from .types import Request, ScheduleDecision, StepResult


@dataclass
class InferenceServer:
    cfg: SystemConfig
    scheduler: Scheduler = field(init=False)
    p_engine: PrefillEngine = field(init=False)
    d_engine: DecodeEngine = field(init=False)

    def __post_init__(self) -> None:
        model = ModelAdapter(self.cfg.models["A_mla"])
        hooks = KernelHooks()
        mk = Megakernel(MegakernelConfig(), hooks)
        self.scheduler = Scheduler(self.cfg)
        self.p_engine = PrefillEngine(
            self.cfg,
            KVStore(block_size=self.cfg.sched.kv_block_size),
            model,
        )
        self.d_engine = DecodeEngine(
            self.cfg,
            KVStore(block_size=self.cfg.sched.kv_block_size),
            model,
            mk,
        )

    def submit(self, req: Request) -> StepResult:
        """提交请求，返回首步结果。"""
        dec = self.scheduler.schedule(req)
        if dec.role == "P":
            return self.p_engine.prefill(req)

        # D 直接 decode（若已有 KV handle）
        handle = self.p_engine.kv_handle(req.rid, 0)
        return self.d_engine.decode_step(req, handle, self.p_engine.kv)

    def run_request(self, req: Request) -> List[StepResult]:
        """完整请求：prefill → decode steps。"""
        results: List[StepResult] = []
        results.append(self.p_engine.prefill(req))
        handle = self.p_engine.kv_handle(req.rid, 0)
        for _ in range(req.max_new_tokens):
            r = self.d_engine.decode_step(req, handle, self.p_engine.kv)
            results.append(r)
            if r.token >= req.max_new_tokens:
                break
        self.p_engine.kv.release(req.rid)
        self.d_engine.kv.release(req.rid)
        return results

    def stats(self) -> Dict[str, object]:
        return {
            "scheduler": self.scheduler.stats(),
            "prefill": self.p_engine.stats(),
            "decode": self.d_engine.stats(),
        }
