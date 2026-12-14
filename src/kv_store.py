"""KV cache 管理：paged block table + pull-based 传输接口。"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .types import KVBlock, Request


@dataclass
class KVStore:
    """单个实例内的 KV 池。P/D 各自持有，权重各存一份。"""
    block_size: int = 16
    max_blocks: int = 4096
    dtype: str = "fp8"
    blocks: Dict[int, KVBlock] = field(default_factory=dict)
    free_ids: List[int] = field(default_factory=list)
    # per-request block table
    tables: Dict[str, List[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.free_ids = list(range(self.max_blocks - 1, -1, -1))

    def allocate(self, req: Request, layer_id: int, n_tokens: int) -> Optional[KVBlock]:
        if not self.free_ids:
            return None
        n_blocks = (n_tokens + self.block_size - 1) // self.block_size
        ids = [self.free_ids.pop() for _ in range(n_blocks)]
        self.tables.setdefault(req.rid, []).extend(ids)
        block = KVBlock(
            block_id=ids[0],
            req_id=req.rid,
            layer_id=layer_id,
            start_pos=0,
            n_tokens=n_tokens,
            dtype=self.dtype,
        )
        for i in ids:
            self.blocks[i] = block
        return block

    def get_handle(self, req_id: str, layer_id: int) -> Optional[int]:
        """返回 KV handle，供 D 端 pull。"""
        table = self.tables.get(req_id, [])
        for bid in table:
            b = self.blocks.get(bid)
            if b and b.layer_id == layer_id:
                return b.block_id
        return None

    def release(self, req_id: str) -> None:
        for bid in self.tables.pop(req_id, []):
            self.blocks.pop(bid, None)
            self.free_ids.append(bid)

    def pull(self, handle: int, src: "KVStore") -> Optional[KVBlock]:
        """D 端按 handle 从 P 端拉取。真实实现走卡间直连。"""
        block = src.blocks.get(handle)
        if block is None:
            return None
        # 真实实现：DMA / peer copy + scale 与 RoPE 分量分离搬运
        return block

    def stats(self) -> Dict[str, int]:
        return {
            "total": self.max_blocks,
            "used": self.max_blocks - len(self.free_ids),
            "free": len(self.free_ids),
        }
