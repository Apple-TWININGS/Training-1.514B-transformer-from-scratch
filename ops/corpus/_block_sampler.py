"""把采样器从「每步 memmap 切片」改成「顺序大块读 + 后台预取」。

瓶颈在哪（实测 16.4k tok/s vs 纯 DDP 29.6k）
--------------------------------------------
`MaskedSampler.next_tokens()` 每步做：选 profile → 选分片 → 对 memmap 按篇切片 →
`np.concatenate` 拼一段 → 再从中切窗口。每步触发几十次页错误（memmap 懒加载），
而且全部发生在**训练主线程**上，GPU 干等着。

三条改法
--------
1. **分片列表缓存**：不再每次抽签 glob 目录（86 profile × 每步多次 = 每秒上千次 stat）；
2. **顺序大块读**：当前分片一次读 8M token 进 RAM，之后几十步都从 buffer 顺序切；
3. **后台预取线程**：`queue.Queue(maxsize=depth)`，GPU 算这一步时 CPU 已在读下一块。

buffer 是**顺序消费**的：`_buf_pos` 每步前移 `need`，用完才重装。
不能用「随机偏移在同一块里反复切」——那样数据多样性会被锁死在一块里。
"""
from __future__ import annotations

import queue
import threading

import numpy as np

from ops.corpus._masked_sampler import NEW, V20, MaskedSampler, _shard_ok, _SKIP_PROFILES


class BlockSampler(MaskedSampler):
    """在 MaskedSampler 上加顺序读 buffer。对外接口不变（next_tokens）。"""

    def __init__(self, *a, readahead_tokens: int = 16_000_000, **kw) -> None:
        super().__init__(*a, **kw)
        self.readahead = int(readahead_tokens)
        self._buf: np.ndarray = np.zeros(0, dtype=np.uint16)
        self._buf_pos: int = 0

    # ── 顺序读 ──────────────────────────────────────────────
    def _refill(self, profile: str, shard) -> bool:
        """把当前分片的下一段读进 buffer（按篇边界对齐），并推进游标。"""
        starts, lengths = self._index_of(shard, profile)
        state = self.cursor.get(profile)
        pos = state[1] if state else 0
        if pos >= len(starts):
            self._buf = np.zeros(0, dtype=np.uint16)
            self._buf_pos = 0
            return False
        data = self._data(shard)
        chunks, got, i = [], 0, pos
        while i < len(starts) and got < self.readahead:
            s, ln = int(starts[i]), int(lengths[i])
            chunks.append(np.asarray(data[s:s + ln]))
            got += ln
            i += 1
        self._buf = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)
        self._buf_pos = 0
        self.cursor[profile] = [shard, i]
        return self._buf.size > 0

    def next_tokens(self, need: int) -> np.ndarray:
        for _ in range(200):
            #: 顺序消费：不重复取同一段，也不做「随机偏移再切」的额外拷贝
            if self._buf_pos + need + 1 <= self._buf.size:
                win = self._buf[self._buf_pos: self._buf_pos + need + 1]
                self._buf_pos += need
                #: 2026-11-22 修：注入必须写在**这个** return 上。
                #: 之前写在 MaskedSampler.next_tokens 里，而它被本方法覆写 → 永不执行。
                return self._eos_fix(win)

            r = self.rng.random() * self.total
            acc, bucket = 0.0, self.buckets[-1][0]
            for b, w in self.buckets:
                acc += w
                if r <= acc:
                    bucket = b
                    break
            profs = [p for p in (self.map.get(bucket) or []) if p not in self._dead]
            if not profs:
                continue
            if self.pw and any(p in self.pw for p in profs):
                ws = [max(1e-9, self.pw.get(p, 1e-9)) for p in profs]
                tot = sum(ws)
                x, prof = self.rng.random() * tot, profs[-1]
                for p, w in zip(profs, ws):
                    x -= w
                    if x <= 0:
                        prof = p
                        break
            else:
                prof = profs[self.rng.randrange(len(profs))]

            shard = None
            state = self.cursor.get(prof)
            if state:
                cand, cpos = state
                starts, lengths = self._index_of(cand, prof)
                if cpos < len(starts) - 8:
                    shard = cand
            if shard is None:
                bins = self._shards.get(prof)
                if bins is None:
                    bins = []
                    for root in (NEW, V20):
                        d = root / prof
                        if d.is_dir():
                            #: 2026-11-22 修：分片级样板词筛查也要写在这里。
                            #: 之前只加在 MaskedSampler 的分片列表里，而本类自己
                            #: 建 `_shards` 缓存 → 筛查同样从未生效（skypile 42%、
                            #: md_gov 33% 样板词的语料一直在进）。
                            bins = [b for b in sorted(d.glob("*.bin"))
                                    if b.stat().st_size > 1 << 20
                                    and (prof not in _SKIP_PROFILES or _shard_ok(b))]
                            if bins:
                                break
                    self._shards[prof] = bins
                if not bins:
                    self._dead.add(prof)
                    continue
                shard = bins[self.rng.randrange(len(bins))]
                self.cursor[prof] = [shard, 0]
            if self._refill(prof, shard):
                #: 2026-11-07：把「这个 buffer 属于哪个桶/profile」挂在采样器上，
                #: 由 Prefetcher 与 batch 一起入队。训练器据此把 bucket 写进 log.jsonl，
                #: 从此不必再用离线重放去反推 profile（那是跨 profile 误判的根源）。
                self.last_bucket = bucket
                self.last_prof = prof
                self._buf_pos = 0
                continue
        raise RuntimeError("采样失败：配额表里的桶都没有可用数据")


class Prefetcher:
    """后台线程持续产出 batch，训练主线程只做 get()。"""

    def __init__(self, sampler, need: int, depth: int = 6) -> None:
        self.sampler = sampler
        self.need = int(need)
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.err: Exception | None = None
        self.t = threading.Thread(target=self._run, daemon=True, name="token-prefetch")
        self.t.start()

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                batch = self.sampler.next_tokens(self.need)
                #: 与 batch 一起入队，避免主线程读到「预取线程已经又换了 buffer」的
                #: 错位（depth=8，采样器领先主线程 8 步）
                tag = (getattr(self.sampler, "last_prof", "?"),
                       getattr(self.sampler, "last_bucket", "?"))
            except Exception as exc:          #: 出错要留痕，不能让训练静默卡住
                self.err = exc
                self.stop.set()
                return
            while not self.stop.is_set():
                try:
                    self.q.put((batch, tag), timeout=0.5)
                    break
                except queue.Full:
                    continue

    def get(self):
        """返回 (batch, (profile, bucket))。"""
        if self.err is not None:
            raise self.err
        return self.q.get()

    def close(self) -> None:
        self.stop.set()
        self.t.join(timeout=5)
