"""PD 调度器：按 SLO 选 P/D 实例，按算术强度决定角色。"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import SystemConfig
from .types import Request, ScheduleDecision


@dataclass
class Scheduler:
    cfg: SystemConfig
    p_load: List[int] = field(default_factory=list)
    d_load: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.p_load = [0] * self.cfg.p_instances
        self.d_load = [0] * self.cfg.d_instances

    def decide_role(self, req: Request) -> str:
        """按输入长度与 SLO 决定 P 或 D。"""
        s = self.cfg.sched
        if req.prompt_len > s.m_prefill_threshold:
            return "P"
        return "D"

    def schedule(self, req: Request) -> ScheduleDecision:
        role = self.decide_role(req)
        if role == "P":
            idx = self._least_loaded(self.p_load)
            self.p_load[idx] += 1
            ttft = self._estimate_ttft(req)
            return ScheduleDecision(req.rid, "P", idx, estimated_ttft_ms=ttft)
        idx = self._least_loaded(self.d_load)
        self.d_load[idx] += 1
        itl = self._estimate_itl(req)
        return ScheduleDecision(req.rid, "D", idx, estimated_itl_ms=itl)

    def complete(self, dec: ScheduleDecision) -> None:
        if dec.role == "P" and 0 <= dec.target_instance < len(self.p_load):
            self.p_load[dec.target_instance] = max(0, self.p_load[dec.target_instance] - 1)
        elif dec.role == "D" and 0 <= dec.target_instance < len(self.d_load):
            self.d_load[dec.target_instance] = max(0, self.d_load[dec.target_instance] - 1)

    def _least_loaded(self, loads: List[int]) -> int:
        if not loads:
            return 0
        return min(range(len(loads)), key=lambda i: loads[i])

    def _estimate_ttft(self, req: Request) -> float:
        # 设计假设：与 prompt_len 线性相关，与 P 卡算力成反比
        cap = self.cfg.p_card.bf16_tflops / 480.0
        return req.prompt_len * 0.01 / cap

    def _estimate_itl(self, req: Request) -> float:
        # 设计假设：与 D 卡带宽成反比
        cap = self.cfg.d_card.bw_tbs / 1.8
        return 10.0 / cap

    def stats(self) -> Dict[str, List[int]]:
        return {"p_load": list(self.p_load), "d_load": list(self.d_load)}
