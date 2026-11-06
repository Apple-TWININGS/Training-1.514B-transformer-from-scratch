# -*- coding: utf-8 -*-
"""判断「相邻 step 是不是同一篇文档」，并给出 ①(单桶批) vs ②(近似记忆) 的判据。

机制（`ops/corpus/_block_sampler.py`）
------------------------------------
  1. `_refill()` 把当前分片里连续的若干篇读进 8M token 的 buffer（按篇边界对齐）
  2. `next_tokens()` 从 buffer **顺序切片**：`win = buf[pos:pos+need+1]; pos += need`

⇒ 相邻 step 是同一段连续文本的相邻窗口。本脚本把这层关系显式记录下来。

三个问题
--------
A. 相邻两步落在同一篇吗？窗口跨几篇？
B. 同一篇有没有被**真正读过两遍**？（②「已见过导致 loss 偏低」的必要条件）
   判定方式：累计每篇被喂出去的 token 数，若显著超过篇长 ⇒ 重复读取。
   （窗口长 need+1、步进 need，相邻窗口天然重叠 1 个 token，用作 label，不算重复。）
C. 每 profile 的 loss 分布（验证 ①）。

用法
  python _doc_continuity.py                 # 跑到日志里最大的 step
  python _doc_continuity.py 20000           # 指定步数
  python _doc_continuity.py --bucket-loss   # 附带每 profile 的 loss 与 EMA
产物：/root/_doc_continuity.json
"""
import bisect
import json
import os
import pathlib
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, "/root/repo")
os.environ.setdefault("RANK", "0")

from ops.corpus._block_sampler import BlockSampler  # noqa: E402

QUOTA_F = pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
PROF_F = pathlib.Path("/root/v21/v21_profiles_v3.json")
VAL_F = pathlib.Path("/root/autodl-tmp/val/v21b/val_index_clean.json")
SRC = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
LOGJ = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
OUT = pathlib.Path("/root/_doc_continuity.json")

MICRO, SEQ = 3, 4096
NEED = MICRO * SEQ
SEED = 1234
TOL = 4                      #: 允许的 token 重叠误差


def load_buckets() -> dict:
    import ast
    for n in ast.parse(SRC.read_text(encoding="utf-8")).body:
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
            return ast.literal_eval(n.value)
    raise SystemExit("找不到 BUCKETS")


class DocSampler(BlockSampler):
    """记录 buffer 内每篇长度，并把每次窗口的落点换算成「篇序号 + 偏移」。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.buf_lens = []
        self.buf_cum = [0]
        self.buf_ids = []
        self.cur_refill = -1
        self.cur_prof = None
        self.last_span = None

    def _refill(self, profile, shard):
        st = self.cursor.get(profile)
        pos0 = st[1] if st else 0
        ok = super()._refill(profile, shard)
        if not ok:
            return ok
        starts, lengths = self._index_of(shard, profile)
        pos1 = self.cursor[profile][1]
        lens = [int(lengths[j]) for j in range(pos0, pos1)]
        if sum(lens) != int(self._buf.size):        #: 自检
            raise SystemExit("buffer 与篇长之和不一致 %d vs %d" % (sum(lens), self._buf.size))
        self.buf_lens = lens
        self.buf_cum = [0]
        for x in lens:
            self.buf_cum.append(self.buf_cum[-1] + x)
        self.buf_ids = [(shard.name, j) for j in range(pos0, pos1)]
        self.cur_refill += 1
        self.cur_prof = profile
        return ok

    def next_tokens(self, need: int) -> np.ndarray:
        before = self._buf_pos
        ret = super().next_tokens(need)
        pos = before if self._buf_pos == before + need else 0
        i0 = max(0, bisect.bisect_right(self.buf_cum, pos) - 1)
        i1 = min(len(self.buf_ids) - 1,
                 max(i0, bisect.bisect_right(self.buf_cum, pos + need) - 1))
        self.last_span = (self.cur_refill, i0, i1,
                          self.buf_ids[i0], self.buf_ids[i1], pos)
        return ret


def main() -> int:
    do_bucket = "--bucket-loss" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    losses = []
    for line in LOGJ.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            losses.append((int(r["step"]), float(r["loss"])))
    target = int(args[0]) if args else max(s for s, _ in losses)

    B = load_buckets()
    quota = json.loads(QUOTA_F.read_text(encoding="utf-8"))["by_bucket"]
    pw = {k: float(v.get("masked_tokens") or v.get("kept_tokens") or 1)
          for k, v in json.loads(PROF_F.read_text(encoding="utf-8")).items()}
    excl = {}
    if VAL_F.is_file():
        for r in json.loads(VAL_F.read_text(encoding="utf-8")):
            excl.setdefault(str(r["shard"]), set()).add(int(r["off"]))

    s = DocSampler(quota, B, seed=SEED, profile_weights=pw, exclude=excl)
    print("need = %d · readahead = %.1fM · 目标 %d 步 · seed %d"
          % (NEED, s.readahead / 1e6, target, SEED), flush=True)

    t0 = time.time()
    served = {}                  #: (分片, 篇下标) -> 已喂出的 token 数
    doc_len = {}                 #: (分片, 篇下标) -> 篇长
    rows = []
    prev_last = None
    spans_1 = spans_multi = adj_same = adj_diff = 0

    for step in range(1, target + 1):
        buf = s.next_tokens(NEED)
        k = 0
        while (not buf.any()) or ((buf != 0).mean() < 0.5):
            k += 1
            if k > 2000:
                raise SystemExit("连续 2000 个近全零 batch")
            buf = s.next_tokens(NEED)

        rf, i0, i1, d0, d1, pos = s.last_span
        prof = s.cur_prof
        lo, hi = pos, pos + NEED
        for j in range(i0, i1 + 1):
            a = max(lo, s.buf_cum[j])
            b = min(hi, s.buf_cum[j + 1])
            if b > a:
                key = s.buf_ids[j]
                served[key] = served.get(key, 0) + (b - a)
                doc_len[key] = s.buf_lens[j]

        if i0 == i1:
            spans_1 += 1
        else:
            spans_multi += 1
        same = (prev_last is not None and d0 == prev_last)
        adj_same += int(same)
        adj_diff += int(not same)
        prev_last = d1
        rows.append((step, rf, prof, d0[0], int(same)))

        if step % 4000 == 0:
            print("  step %6d · 篇 %d · 换 buffer %d 次 · %.0f 步/秒"
                  % (step, len(served), s.cur_refill + 1, step / (time.time() - t0)),
                  flush=True)

    tot = len(rows)
    reread = [(k, served[k], doc_len[k]) for k in served if served[k] > doc_len[k] + TOL]
    exact = sum(1 for k in served if served[k] == doc_len[k])

    print("\n=== A. 相邻两步的落点 ===")
    print("  与上一步落在同一篇 %d 步 (%.1f%%) · 跨篇 %d 步 (%.1f%%)"
          % (adj_same, 100 * adj_same / tot, adj_diff, 100 * adj_diff / tot))
    print("  窗口只覆盖 1 篇 %d 步 (%.1f%%) · 覆盖多篇 %d 步 (%.1f%%)"
          % (spans_1, 100 * spans_1 / tot, spans_multi, 100 * spans_multi / tot))
    print("  ⇒ 窗口平均覆盖 %.2f 篇（窗口 %d token）" % (1 + spans_multi / tot, NEED))

    print("\n=== B. 同一篇是否被读过两遍 ===")
    print("  访问过的篇 = %d" % len(served))
    print("  喂出 token 恰好等于篇长（完整读过且只读一遍）= %d 篇 (%.2f%%)"
          % (exact, 100 * exact / max(1, len(served))))
    print("  喂出 token 超过篇长 +%d（重复读取）= %d 篇 (%.3f%%)"
          % (TOL, len(reread), 100 * len(reread) / max(1, len(served))))
    for k, n, ln in reread[:5]:
        print("    %s 喂出 %d / 篇长 %d" % (k, n, ln))
    if not reread:
        print("  ⇒ **没有任何一篇被读两遍。** ②「同一文档已见过导致 loss 偏低」机制上不成立：")
        print("    每步是独立的 3×4096 窗口前向，step 之间不传递任何状态，也没有内容重复。")

    print("\n=== C. 各 profile 占的步数 ===")
    c = Counter(r[2] for r in rows)
    for p, n in c.most_common():
        print("  %-18s %6d 步 (%.1f%%)" % (p, n, 100 * n / tot))

    if do_bucket:
        step2 = {r[0]: r[2] for r in rows}
        byp = defaultdict(list)
        for st, ls in losses:
            p = step2.get(st)
            if p:
                byp[p].append(ls)
        print("\n=== D. 每 profile 的 loss（① 的直接证据）===")
        print("  %-18s %5s %8s %8s %8s" % ("profile", "n", "均值", "最小", "最大"))
        for p, v in sorted(byp.items(), key=lambda kv: -np.mean(kv[1])):
            print("  %-18s %5d %8.3f %8.3f %8.3f"
                  % (p, len(v), float(np.mean(v)), min(v), max(v)))

        e, ema_a = None, 0.02
        for st, ls in losses:
            e = ls if e is None else (1 - ema_a) * e + ema_a * ls
        print("\n=== E. 最近 8 个日志点的 EMA（alpha=0.02 ≈ 2500 步）===")
        e, tail = None, []
        for st, ls in losses:
            e = ls if e is None else (1 - ema_a) * e + ema_a * ls
            tail.append((st, ls, e))
        for st, ls, ev in tail[-8:]:
            print("  step %6d  EMA %6.4f  (单点 %6.4f)" % (st, ev, ls))
        half = len(tail) // 2
        print("  EMA 前半段末 %0.3f → 末尾 %0.3f（%+.3f）"
              % (tail[half][2], tail[-1][2], tail[-1][2] - tail[half][2]))

    OUT.write_text(json.dumps({
        "target": target, "need": NEED, "readahead": s.readahead,
        "adjacent_same_doc": adj_same, "adjacent_cross_doc": adj_diff,
        "window_single_doc": spans_1, "window_multi_doc": spans_multi,
        "docs_visited": len(served), "docs_reread": len(reread),
        "docs_exact_once": exact,
    }, ensure_ascii=False), encoding="utf-8")
    print("\n写出 %s · 用时 %.1f 分钟" % (OUT, (time.time() - t0) / 60))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
