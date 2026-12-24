"""paged_kv.py — paged KV cache ka block manager.

v0.4 ZIP truncation me kho gaya tha. Tests se rebuild (24 Dec 2026).

Kaam: ek request ke tokens ko blocks me baanto. Block free na ho to
MemoryError. Duplicate request id -> ValueError. Prefix cache se
blocks reuse ho sakte hain (retain + lookup).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class BlockHandle:
    """Ek request ke blocks ka handle."""
    block_ids: list = field(default_factory=list)


class PagedKVBlockManager:
    def __init__(self, num_blocks: int, block_size: int, prefix_capacity: int = 1):
        if num_blocks < 1:
            raise ValueError("num_blocks >= 1 chahiye")
        if block_size < 1:
            raise ValueError("block_size >= 1 chahiye")
        if prefix_capacity < 0:
            raise ValueError("prefix_capacity >= 0 chahiye")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.prefix_capacity = prefix_capacity
        self._free = list(range(num_blocks))          # free block ids
        self._req: dict[str, list[int]] = {}          # request id -> blocks
        self._prefix: OrderedDict = OrderedDict()     # key -> block_ids
        self._prefix_blocks: set[int] = set()         # blocks held by prefix cache

    # ── state ──
    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def _need(self, n_tokens: int) -> int:
        if n_tokens <= 0:
            raise ValueError("n_tokens > 0 chahiye")
        return (n_tokens + self.block_size - 1) // self.block_size

    # ── prefix ──
    @staticmethod
    def prefix_key(tokens, model_id):
        """Prefix ka key — tokens + model id."""
        return (tuple(tokens), model_id)

    def lookup_prefix(self, key):
        return self._prefix.get(key)

    def _retain(self, key, blocks):
        """blocks ko prefix cache me daalo. Purana evict ho to blocks free."""
        if key in self._prefix:
            return
        while len(self._prefix) >= self.prefix_capacity and self._prefix:
            _, old_blocks = self._prefix.popitem(last=False)
            for b in old_blocks:
                self._prefix_blocks.discard(b)
                if b not in self._free:
                    self._free.append(b)
        self._prefix[key] = list(blocks)
        self._prefix_blocks.update(blocks)

    # ── allocate / release ──
    def allocate(self, request_id: str, n_tokens: int) -> BlockHandle:
        if request_id in self._req:
            raise ValueError(f"request id already exists: {request_id}")
        need = self._need(n_tokens)
        if need > len(self._free):
            raise MemoryError(
                f"need {need} blocks, free {len(self._free)}")
        blocks = [self._free.pop() for _ in range(need)]
        self._req[request_id] = blocks
        return BlockHandle(block_ids=list(blocks))

    def reuse_prefix(self, request_id: str, key, n_tokens: int) -> BlockHandle:
        """Prefix cache ke blocks se request banao — naya block nahi lena."""
        if request_id in self._req:
            raise ValueError(f"request id already exists: {request_id}")
        blocks = self._prefix.get(key)
        if blocks is None:
            return self.allocate(request_id, n_tokens)
        self._req[request_id] = list(blocks)
        return BlockHandle(block_ids=list(blocks))

    def release(self, request_id: str, retain_prefix_key=None):
        if request_id not in self._req:
            raise ValueError(f"unknown request id: {request_id}")
        blocks = self._req.pop(request_id)
        if retain_prefix_key is not None:
            self._retain(retain_prefix_key, blocks)
            return
        # jo block prefix cache me hai use free mat karo
        for b in blocks:
            if b in self._prefix_blocks:
                continue
            if b not in self._free:
                self._free.append(b)

__all__ = ["BlockHandle", "PagedKVBlockManager"]
