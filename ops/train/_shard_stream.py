"""流式分片加载器：019 盘小、语料在 002，边训边预取。

为什么成立
----------
1B 训练 35,100 tok/s × 2 B/token = **70 KB/s** 的 token 数据。
一个分片 900 MB 够跑 **3.5 小时**；002→019 rsync 一片只要 14 秒（65 MB/s）。
所以本地只需常驻 2–3 片（~3 GB），训练完全不必等 IO。

工作方式
--------
· 每个 epoch 把分片顺序打乱一次，**顺序消费**（不是随机跳分片）——
  这样「下一个要哪个分片」是确定的，才能提前预取。
· 当前分片内随机取窗口（保证多样性）。
· 后台线程：当前分片一加载就用 rsync 拉下一个，落地后原子 rename。
· 本地缓存超过 `keep` 片就删最旧的（只删自己下到 cache 目录的副本）。
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import subprocess
import threading
import time

import numpy as np

EOS = 1


def say(*a):
    if int(os.environ.get("RANK", 0)) == 0:
        print(*a, flush=True)


class StreamingShards:
    def __init__(self, manifest_root: pathlib.Path, cache_dir: pathlib.Path,
                 peer: str, keep: int = 3):
        man = json.loads((manifest_root / "manifest.json").read_text(encoding="utf-8"))
        self.items = []          #: (prof, file, tokens, remote_path)
        for prof in sorted(man["profiles"]):
            for s in man["profiles"][prof]["shards"]:
                n = int(s.get("tokens") or (s.get("bytes", 0) // 2))
                self.items.append((prof, s["file"], n,
                                   f"{manifest_root}/{prof}/{s['file']}"))
        self.total = sum(x[2] for x in self.items)
        self.cache = cache_dir
        self.cache.mkdir(parents=True, exist_ok=True)
        self.peer = peer
        self.keep = keep
        self.order = list(range(len(self.items)))
        random.shuffle(self.order)
        self.pos = 0
        self.mm = None
        self.cur_n = 0
        self._lock = threading.Lock()
        self._fetching: set[int] = set()
        say(f"[stream] 分片 {len(self.items)} 个 / {self.total:,} token · "
            f"缓存目录 {self.cache} · 常驻 {keep} 片")

    # ── 缓存管理 ────────────────────────────────────────────────
    def local_path(self, idx: int) -> pathlib.Path:
        prof, fn, n, _ = self.items[idx]
        return self.cache / prof / fn

    def _have(self, idx: int) -> bool:
        p = self.local_path(idx)
        return p.exists() and p.stat().st_size == self.items[idx][2] * 2

    def _fetch(self, idx: int):
        if self._have(idx) or idx in self._fetching:
            return
        with self._lock:
            if idx in self._fetching:
                return
            self._fetching.add(idx)
        try:
            prof, fn, n, remote = self.items[idx]
            dst = self.local_path(idx)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".part")
            t0 = time.time()
            #: 走 002 的 ssh（019 上已有 id_ed25519 授权）
            cmd = ["rsync", "-a", "--timeout=180",
                   "-e", "ssh -p 20639 -i <HOME>/.ssh/id_ed25519 "
                         "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
                         "-o BatchMode=yes",
                   f"{self.peer}:{remote}", str(tmp)]
            subprocess.run(cmd, check=True)
            os.replace(tmp, dst)
            say(f"[stream] 预取 {prof}/{fn} {dst.stat().st_size/1e9:.2f} GB "
                f"{time.time()-t0:.0f}s")
            self._evict(keep_idx=idx)
        except Exception as e:  # noqa: BLE001
            say(f"[stream] ⚠️ 预取失败 {idx}: {type(e).__name__} {e}")
        finally:
            with self._lock:
                self._fetching.discard(idx)

    def _evict(self, keep_idx: int):
        """缓存超过 keep 片时删最旧的（含刚下完的那片）。"""
        files = sorted(self.cache.rglob("*.bin"), key=lambda p: p.stat().st_mtime)
        while len(files) > self.keep:
            p = files.pop(0)
            if p == self.local_path(keep_idx):
                continue
            try:
                p.unlink()
            except OSError:
                pass

    def _prefetch_async(self, idx: int):
        if self._have(idx):
            return
        threading.Thread(target=self._fetch, args=(idx,), daemon=True).start()

    # ── 加载当前分片 + 触发预取 ──────────────────────────────────
    def advance(self):
        idx = self.order[self.pos]
        self.pos = (self.pos + 1) % len(self.order)
        if not self._have(idx):
            say(f"[stream] 当前分片不在本地，同步拉取 #{idx} …")
            self._fetch(idx)
        p = self.local_path(idx)
        self.mm = np.memmap(p, dtype=np.uint16, mode="r")
        self.cur_n = self.items[idx][2]
        #: 预取接下来的 1~2 片
        for k in range(1, self.keep):
            nxt = self.order[(self.pos + k - 1) % len(self.order)]
            self._prefetch_async(nxt)
        return idx

    def batch(self, micro: int, seq: int, rng: random.Random):
        """返回 (x, y)，形状 (micro, seq)，int64。"""
        assert self.mm is not None
        out_x = np.empty((micro, seq), dtype=np.int64)
        out_y = np.empty((micro, seq), dtype=np.int64)
        hi = max(1, self.cur_n - seq - 1)
        for i in range(micro):
            off = rng.randrange(0, hi)
            w = self.mm[off:off + seq + 1].astype(np.int64)
            out_x[i] = w[:-1]
            out_y[i] = w[1:]
        return out_x, out_y
