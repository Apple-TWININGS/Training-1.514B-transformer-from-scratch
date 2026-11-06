# -*- coding: utf-8 -*-
"""离线重放 rank0 的采样器，拿到「每一步读的是哪个 profile」。

为什么只重放 rank0
------------------
`_train_1b_v2.py` 打日志时**没有 all_reduce loss**：

    tot = float(tot_t)                     # 第 402 行，就是本 rank 自己的 CE
    say(f"  step {step} · loss {tot / a.accum:.4f} ...")

所以日志里的 loss 是 **rank0 自己那批数据**的交叉熵，和 rank1 无关。
rank0 的采样器 seed = 1234 + RANK = 1234。

为什么平台段是 ~650 步
----------------------
`feed = Prefetcher(sampler, need=a.micro * a.seq, ...)` → need = 3 × 4096 = 12,288
`BlockSampler` 一次 `_refill` 读 READAHEAD = 8,000,000 token 进 buffer，
之后的步**顺序切片、不再碰 RNG**：

    8,000,000 / 12,288 = 651.04 步

⇒ 一个平台段 = 一个 8M token buffer = 一个 profile。

重放要做对的三件事
------------------
1. seed 必须是 1234，且**只**用 BlockSampler 一个消费者（预取深度不影响顺序）；
2. 配额 / BUCKETS / pw / 验证集排除表必须与训练时**逐字一致**；
3. 必须复刻「跳过全零/近全零 batch」那段循环 —— 它会额外消耗采样器输出，
   不跳过的话 step↔profile 的对齐会从 judgement_zh 零区开始整体错位。

产物：/root/_replay_map.json  {"per_step": [[step, profile, shard], ...],
                                "refills": [...], "skips": [...]}
"""
import importlib.util
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, "/root/repo")
os.environ.setdefault("RANK", "0")

from ops.corpus._block_sampler import BlockSampler  # noqa: E402

QUOTA_F = pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
PROF_F = pathlib.Path("/root/v21/v21_profiles_v3.json")
VAL_F = pathlib.Path("/root/autodl-tmp/val/v21b/val_index_clean.json")
OUT = pathlib.Path("/root/_replay_map.json")

MICRO, SEQ = 3, 4096
NEED = MICRO * SEQ          #: 12,288
SEED = 1234 + int(os.environ.get("RANK", "0"))
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 16400


def load_buckets() -> dict:
    """从训练器源码里取 BUCKETS（导入有副作用，失败就退回 ast 解析）。"""
    p = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
    try:
        spec = importlib.util.spec_from_file_location("_t1b", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m.BUCKETS
    except Exception as exc:                     #: 导入失败不阻塞，走 ast
        print("  [warn] 导入训练器失败（%s），改用 ast 解析 BUCKETS" % type(exc).__name__)
        import ast
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "BUCKETS":
                return ast.literal_eval(node.value)
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if getattr(t, "id", "") == "BUCKETS":
                        return ast.literal_eval(node.value)
        raise SystemExit("❌ 源码里找不到 BUCKETS")


class RecordingSampler(BlockSampler):
    """记录每次 _refill 用的是哪个 profile / 分片、装了多少 token。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cur_prof = None
        self.cur_shard = None
        self.refills = []

    def _refill(self, profile, shard):
        ok = super()._refill(profile, shard)
        if ok:
            self.cur_prof = profile
            self.cur_shard = shard.name
            self.refills.append({"profile": profile, "shard": shard.name,
                                 "buf_tokens": int(self._buf.size)})
        return ok


def main() -> int:
    t0 = time.time()
    BUCKETS = load_buckets()
    quota = json.loads(QUOTA_F.read_text(encoding="utf-8"))["by_bucket"]
    pw = {k: float(v.get("masked_tokens") or v.get("kept_tokens") or 1)
          for k, v in json.loads(PROF_F.read_text(encoding="utf-8")).items()}
    excl: dict[str, set] = {}
    if VAL_F.is_file():
        for r in json.loads(VAL_F.read_text(encoding="utf-8")):
            excl.setdefault(str(r["shard"]), set()).add(int(r["off"]))

    print("配额桶 =", len(quota), "· BUCKETS 桶 =", len(BUCKETS), "· profile 权重 =", len(pw))
    print("验证集排除：%d 片 / %d 篇" % (len(excl), sum(len(v) for v in excl.values())))
    print("seed = %d · need = %d · 目标 %d 步" % (SEED, NEED, TARGET), flush=True)

    s = RecordingSampler(quota, BUCKETS, seed=SEED, profile_weights=pw, exclude=excl)
    print("readahead = %.1fM token → 每块约 %.0f 步"
          % (s.readahead / 1e6, s.readahead / NEED), flush=True)

    per_step = []
    skips = []
    t_last = time.time()
    for step in range(1, TARGET + 1):
        buf = s.next_tokens(NEED)
        k = 0
        while (not buf.any()) or ((buf != 0).mean() < 0.5):
            k += 1
            if k > 2000:
                raise SystemExit("连续 2000 个近全零 batch，和训练时的守卫一致，停")
            buf = s.next_tokens(NEED)
        if k:
            skips.append([step, k])
        per_step.append([step, s.cur_prof, s.cur_shard])

        if step % 2000 == 0:
            el = time.time() - t0
            print("  step %6d · 已换块 %2d 次 · 跳过 batch %d · %.0f 步/秒"
                  % (step, len(s.refills), sum(x[1] for x in skips), step / el),
                  flush=True)
            t_last = time.time()

    OUT.write_text(json.dumps({"seed": SEED, "need": NEED, "target": TARGET,
                               "readahead": s.readahead,
                               "per_step": per_step, "refills": s.refills,
                               "skips": skips}, ensure_ascii=False), encoding="utf-8")
    print("\n写出 %s（%.2f MB）· 用时 %.1f 分钟"
          % (OUT, OUT.stat().st_size / 1e6, (time.time() - t0) / 60), flush=True)

    #: 摘要：每个 profile 占了多少步
    from collections import Counter
    c = Counter(p for _, p, _ in per_step)
    print("\n=== 各 profile 占的步数（rank0 视角）===")
    tot = sum(c.values())
    for p, n in c.most_common():
        print("  %-20s %6d 步  %5.1f%%" % (p, n, 100 * n / tot))
    print("\n换块次数 =", len(s.refills), "· 平均每块 %.0f 步"
          % (tot / max(1, len(s.refills))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
