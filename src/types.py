"""核心数据结构：请求、KV、调度决策。"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Request:
    rid: str
    prompt_len: int
    max_new_tokens: int
    slo_ttft_ms: float = float("inf")
    slo_itl_ms: float = float("inf")
    prefix_hash: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KVBlock:
    """KV 块句柄。D 端按 handle 拉取，不主动推送。"""
    block_id: int
    req_id: str
    layer_id: int
    start_pos: int
    n_tokens: int
    dtype: str = "fp8"
    scale: float = 1.0
    rope_offset: int = 0


@dataclass
class RouteMeta:
    """路由元数据：count/plan/scatter 的输出。"""
    expert_offsets: List[int]
    token_ids: List[int]
    route_weights: List[float]
    n_experts: int
    top_k: int


@dataclass
class PhaseSignal:
    """单 kernel 内 phase 位掩码。替代 PDL。"""
    RECV_DONE = 1 << 0
    GEMM1_DONE = 1 << 1
    GEMM2_DONE = 1 << 2
    COMBINE_DONE = 1 << 3

    def __init__(self) -> None:
        self.flags = 0

    def set(self, bit: int) -> None:
        self.flags |= bit

    def wait(self, bit: int) -> None:
        # 真实实现：原子 load + acquire 语义轮询
        while not (self.flags & bit):
            pass


@dataclass
class ScheduleDecision:
    req_id: str
    role: str  # "P" | "D"
    target_instance: int
    kv_handle: Optional[int] = None
    estimated_ttft_ms: float = 0.0
    estimated_itl_ms: float = 0.0


@dataclass
class StepResult:
    token: int
    logits: List[float] = field(default_factory=list)
    latency_ms: float = 0.0
    n_launches: int = 1
    scratch_bytes: int = 0
    fail_ratio: float = 0.0
