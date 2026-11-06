#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""掩码感知采样器（替换 `_train_1b_v2.py` 里的 Sampler）。

为什么必须换
------------
原采样器按**字节偏移随机取窗口**，`load_mask()` 定义了却从没调用 → 去重/质量掩码形同虚设：
`md_code` 删掉的 66%、`jihu_java` 删掉的 98.2% 会被重新喂回去，防复读结论对 30B 不成立。

做法
----
每个分片**惰性建一次索引**（首次用到时）：
1. 读 bin（uint16）→ 找 EOS(=1) 位置 → 得到每篇的区间
2. 与 `keep.npy` × `dedup_keep.npy` 对齐（取 min 长度）
3. 只保留掩码为 True 的篇
抽样：按配额选桶 → 桶内按**可用 token 占比**选 profile → 选分片 → 在保留篇里取 `need+1` 个 token
（篇不够长时自动接下一篇，保证连续）
"""
from __future__ import annotations

import json
import pathlib
import random

import numpy as np

V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
MASKS = pathlib.Path("/root/v21/masks")


def _load_mask(profile: str) -> np.ndarray | None:
    m = None
    for name in ("keep.npy", "dedup_keep.npy"):
        p = MASKS / profile / name
        if p.is_file():
            a = np.asarray(np.load(p, mmap_mode="r"), dtype=bool)
            if m is None:
                m = a
            else:
                n = min(len(m), len(a))
                m = m[:n] & a[:n]
    return m


class MaskedSampler:
    """按配额 + 掩码抽 token。索引惰性建，缓存在内存（每个分片一份）。"""

    def __init__(self, quota: dict[str, float], buckets: dict[str, list[str]],
                 seed: int = 0, profile_weights: dict[str, float] | None = None,
                 exclude: dict[str, set[int]] | None = None) -> None:
        self.rng = random.Random(seed)
        self.buckets = [(b, w) for b, w in quota.items() if w > 0]
        self.map = buckets
        self.base = list(self.buckets)          #: 原始配额，切阶段时从这里重算
        self.total = sum(w for _, w in self.buckets)
        self.index: dict[str, tuple[np.ndarray, np.ndarray]] = {}   #: shard → (保留篇起点, 长度)
        self.cache: dict[str, np.ndarray] = {}
        self.pw = profile_weights or {}         #: profile → 权重（kept_tokens）
        self.cursor: dict[str, list] = {}       #: profile → [当前分片, 下一篇下标]
        #: shard → 要排除的篇起点。验证集必须从这里排掉，
        #: 否则 val 篇必然在训练里出现，污染检查再准也只是量误差。
        self.exclude = exclude or {}
        self._shards: dict[str, list] = {}      #: profile → 分片列表（缓存，不重复 glob）
        self._dead: set[str] = set()            #: 确认没数据的分片名，不再抽
        #: 2026-11-06：掩码按「全局篇偏移」切片的缓存与告警去重。
        #: 背景：一个 profile 只有一份掩码，长度 = 全部分片篇数之和；旧代码每片都取
        #: `mask[:len(starts)]`，等于把第 0 片的去重结论套到其余分片上（等价随机保留）。
        self._off_cache: dict[tuple, tuple] = {}
        self._mask_warned: set[str] = set()

    def set_stage(self, scale: dict[str, float]) -> None:
        """按阶段乘数**从原始配额重算**（不在当前权重上连乘，避免跨阶段累积）。"""
        self.buckets = [(b, w * float(scale.get(b, 1.0))) for b, w in self.base
                        if w * float(scale.get(b, 1.0)) > 0]
        self.total = sum(w for _, w in self.buckets) or 1.0

    # ── 建索引 ──────────────────────────────────────────────
    def _data(self, shard: pathlib.Path) -> np.memmap:
        """取分片的 memmap。索引被缓存后 memmap 可能已被 LRU 挤掉，这里保证一定拿得到。"""
        key = str(shard)
        d = self.cache.get(key)
        if d is None:
            #: 用 memmap 而不是 fromfile：不复制 500MB，按页懒加载
            d = np.memmap(shard, dtype=np.uint16, mode="r")
        self.cache[key] = d
        while len(self.cache) > 4:           #: 留最近 4 个分片（虚拟映射，不占 RSS）
            old = next(iter(self.cache))
            if old == key:
                break
            self.cache.pop(old, None)
        return d

    def _mask_slice(self, profile: str, shard: pathlib.Path, n: int) -> tuple[str, int | None]:
        """决定这个分片该用掩码的哪一段（结果缓存）。

        返回 (kind, off)：
          ("ok",    off)  用 mask[off:off+n]；off=None 表示 mask[:n]（单分片掩码的归属片）
          ("all",   None) 该分片不施加掩码（全量保留）
          ("prefix",None) 回退旧行为：每片都取 mask[:n]（并告警一次）
        """
        key = (profile, shard.name)
        hit = self._off_cache.get(key)
        if hit is not None:
            return hit
        kind, off = "prefix", None
        f = MASKS / profile / "offsets.json"
        if f.is_file():
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                mode = d.get("mode")
                info = (d.get("shards") or {}).get(shard.name)
                docs = int(info.get("docs", -1)) if info else -1
                if mode == "global" and docs == n:
                    o = int(info["offset"])
                    kind, off = ("ok", o) if o >= 0 else ("prefix", None)
                elif mode == "single_shard":
                    kind, off = ("ok", None) if docs == n else ("all", None)
            except Exception:
                kind, off = "prefix", None
        if kind == "prefix" and profile not in self._mask_warned:
            self._mask_warned.add(profile)
            print(f"  [mask] {profile}: offsets.json 缺失或篇数不符 → 回退『每片取前缀』",
                  flush=True)
        self._off_cache[key] = (kind, off)
        return kind, off

    def _index_of(self, shard: pathlib.Path, profile: str) -> tuple[np.ndarray, np.ndarray]:
        key = str(shard)
        if key in self.index:
            return self.index[key]
        data = self._data(shard)
        ends = np.flatnonzero(data == 1)
        starts = np.concatenate(([0], ends[:-1] + 1))
        lengths = ends - starts
        ok = lengths >= 64
        starts, lengths = starts[ok], lengths[ok]
        mask = _load_mask(profile)
        if mask is not None:
            #: 2026-11-06 修：原来是无条件 `mask[:len(starts)]`，对多分片 profile 等于
            #: 把第 0 片的去重结论套到每个分片（约等于随机保留 p%）。改为按 offsets.json
            #: 的全局篇偏移切片；offsets 缺失或篇数不符时回退旧行为并告警。
            kind, off = self._mask_slice(profile, shard, len(starts))
            if kind == "ok":
                sl = mask[: len(starts)] if off is None else mask[off:off + len(starts)]
                if len(sl) == len(starts):
                    starts, lengths = starts[sl], lengths[sl]
            elif kind == "prefix":
                if len(mask) >= len(starts):
                    starts, lengths = starts[mask[: len(starts)]], lengths[mask[: len(starts)]]
        #: 排掉验证集的篇（按篇起点比对），保证 val ∩ train = ∅
        exc = self.exclude.get(key)
        if exc:
            bad = np.isin(starts, np.fromiter(exc, dtype=np.int64, count=len(exc)))
            if bad.any():
                starts, lengths = starts[~bad], lengths[~bad]
        #: 缓存在 self.index 里（**按分片**，不是覆盖整个 dict）。
        #: 早先写成 `self.index = {key: ...}` 等于只留一个分片，
        #: 换片就重扫一遍 flatnonzero(500MB)，这是吞吐上不去的直接原因。
        self.index[key] = (starts, lengths)
        if len(self.index) > 64:                     #: 索引很小（每片 ~1.6MB），限一下总量
            for k in list(self.index)[:-48]:
                self.index.pop(k, None)
        return starts, lengths

    # ── 抽样 ────────────────────────────────────────────────
    def next_tokens(self, need: int) -> np.ndarray:
        for _ in range(200):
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
            #: 桶内按 profile 权重抽（没有权重表就是均匀），**不再 90% 粘在上一个 profile**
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

            #: 每个 profile 各自一个顺序游标：同一分片内往后走，不重新随机挑片
            shard, pos = None, 0
            state = self.cursor.get(prof)
            if state:
                cand, cpos = state
                starts, lengths = self._index_of(cand, prof)
                if cpos < len(starts) - 8:
                    shard, pos = cand, cpos
                state = None
            if shard is None:
                #: 分片列表缓存一次。早先是每次抽签都 glob 一遍目录，
                #: 86 个 profile × 每步多次抽签 = 每秒上千次 stat，这是隐形大头。
                bins = self._shards.get(prof)
                if bins is None:
                    bins = []
                    for root in (NEW, V20):   #: 2026-11-05 修：原顺序让 v20/qa(0.21B) 遮蔽 v21/qa(2.41B)，仅影响两处都有的 profile
                        d = root / prof
                        if d.is_dir():
                            bins = [b for b in sorted(d.glob("*.bin"))
                                    if b.stat().st_size > 1 << 20]
                            if bins:
                                break
                    self._shards[prof] = bins
                if not bins:
                    self._dead.add(prof)      #: 空 profile 不再参与抽签
                    continue
                shard = bins[self.rng.randrange(len(bins))]
                starts, lengths = self._index_of(shard, prof)
                pos = 0
            if len(starts) == 0:
                self.cursor.pop(prof, None)
                continue
            self.cursor[prof] = [shard, pos + 1]
            data = self._data(shard)
            i = pos
            got = []
            while len(got) < need + 1 and i < len(starts):
                seg = data[int(starts[i]): int(starts[i]) + int(lengths[i])]
                got.append(seg)
                i += 1
            cat = np.concatenate(got) if got else np.zeros(0, dtype=np.uint16)
            if cat.size < need + 1:
                self.cursor.pop(prof, None)
                continue
            off = self.rng.randrange(0, cat.size - need - 1)
            return cat[off:off + need + 1]
        raise RuntimeError("采样失败：配额表里的桶都没有可用数据（检查掩码是否把整桶删空）")


def patch_trainer(path: pathlib.Path) -> bool:
    """把训练器里的 Sampler 换成 MaskedSampler（保持调用点不变）。"""
    s = path.read_text(encoding="utf-8")
    if "MaskedSampler" in s:
        return False
    s = s.replace("sampler = Sampler(quota, seed=1234 + int(os.environ.get(\"RANK\", 0)))",
                  "sampler = MaskedSampler(quota, BUCKETS, seed=1234 + int(os.environ.get(\"RANK\", 0)))")
    #: 追加 import（放在文件尾部 before main 定义之前）
    s = s.replace("def rank0() -> bool:", "from ops.corpus._masked_sampler import MaskedSampler  # noqa: E402\n\n\ndef rank0() -> bool:")
    path.write_text(s, encoding="utf-8")
    return True


if __name__ == "__main__":
    import sys
    p = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "ops/train/_train_1b_v2.py")
    ok = patch_trainer(p)
    print("已换成 MaskedSampler" if ok else "已存在，跳过", "→", p)
