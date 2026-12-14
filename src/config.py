"""系统配置：全部为设计假设，需按目标硬件实测后替换。"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class HardwareSpec:
    name: str
    bf16_tflops: float
    hbm_gb: float
    bw_tbs: float
    link_gbs: float
    tdp_w: float
    cost_unit: float = 1.0


# 产品级规格假设（非实测）
H_CARD = HardwareSpec("H", 480.0, 64.0, 1.8, 448.0, 800.0, 1.0)
L_CARD = HardwareSpec("L", 400.0, 64.0, 1.6, 448.0, 600.0, 0.75)


@dataclass
class ModelSpec:
    name: str
    n_experts: int
    n_shared: int
    top_k: int
    hidden: int
    moe_inter: int
    n_layers: int
    kv_type: str  # "mla" | "gqa"
    kv_heads: int
    quant: str  # "fp8" | "int8" | "bf16"


MODEL_A = ModelSpec("A_mla", 256, 1, 8, 7168, 2048, 61, "mla", 128, "fp8")
MODEL_B = ModelSpec("B_gqa", 160, 1, 8, 5120, 1536, 92, "gqa", 8, "int8")


@dataclass
class GateConfig:
    """阶段 0 闸门参数（可覆盖）"""
    min_gain: float = 0.05
    min_samples: int = 5
    round: int = 5
    warmup: int = 1
    quality: str = "lower"


@dataclass
class SchedConfig:
    """调度参数（设计假设）"""
    m_prefill_threshold: int = 64   # M > 阈值 → P/H
    m_decode_max: int = 8           # M <= 阈值 → D/L
    comm_cu_ratio: float = 0.20     # 通信 CU 比例起始值
    chunk_count: int = 4            # chunk 数 K 起始值
    kv_block_size: int = 16
    kv_dtype: str = "fp8"


@dataclass
class SystemConfig:
    p_card: HardwareSpec = field(default_factory=lambda: H_CARD)
    d_card: HardwareSpec = field(default_factory=lambda: L_CARD)
    p_instances: int = 1
    d_instances: int = 1
    gate: GateConfig = field(default_factory=GateConfig)
    sched: SchedConfig = field(default_factory=SchedConfig)
    models: Dict[str, ModelSpec] = field(
        default_factory=lambda: {MODEL_A.name: MODEL_A, MODEL_B.name: MODEL_B}
    )

    def card_for(self, role: str) -> HardwareSpec:
        return self.p_card if role == "P" else self.d_card
