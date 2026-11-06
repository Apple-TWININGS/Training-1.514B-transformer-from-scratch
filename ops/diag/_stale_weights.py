# -*- coding: utf-8 -*-
"""权重表里的 masked_tokens 是不是过期了：拿表的修改时间 vs 各 profile 分片的最新时间比。

过期的后果：
  - 单 profile 桶：只影响我们算轮数（pw 不参与抽样），不会影响训练；
  - 多 profile 桶：pw 真的参与按权重抽 profile -> 过期会让某些 profile 被多抽/少抽。
"""
import json
import pathlib
import time

NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
PROF_F = pathlib.Path("/root/v21/v21_profiles_v3.json")

prof = json.loads(PROF_F.read_text(encoding="utf-8"))
t_prof = PROF_F.stat().st_mtime
print("权重表 mtime = %s" % time.strftime("%Y-%m-%d %H:%M", time.localtime(t_prof)))
print("权重表条目 = %d\n" % len(prof))


def bins_of(p):
    for root in (NEW, V20):
        d = root / p
        if d.is_dir():
            ss = [b for b in d.glob("*.bin") if b.stat().st_size > 1 << 20]
            if ss:
                return ss, root.name
    return [], "?"


rows = []
for p, v in prof.items():
    ss, root = bins_of(p)
    if not ss:
        rows.append((p, None, 0, None, None))
        continue
    newest = max(s.stat().st_mtime for s in ss)
    total_b = sum(s.stat().st_size for s in ss)
    rows.append((p, float(v.get("masked_tokens") or 0), len(ss), newest, total_b / 2))

stale = [r for r in rows if r[3] and r[3] > t_prof + 60]
print("=== 分片比权重表新的 profile（%d 个，可疑）===" % len(stale))
print("  %-18s %12s %6s %18s %14s" % ("profile", "表内masked", "片数", "最新分片时间", "原始token"))
for p, mt, n, newest, raw in sorted(stale, key=lambda r: -(r[3] or 0)):
    print("  %-18s %10.1fM %6d %18s %12.1fM"
          % (p, mt / 1e6 if mt else 0, n,
             time.strftime("%Y-%m-%d %H:%M", time.localtime(newest)), raw / 1e6))

print("\n=== novel 专项 ===")
p = "novel"
ss, root = bins_of(p)
print("  表内 masked_tokens = %.1fM" % (prof[p].get("masked_tokens", 0) / 1e6))
print("  分片 %d 个（%s），原始 %.1fM token" % (len(ss), root, sum(s.stat().st_size for s in ss) / 2 / 1e6))
for s in sorted(ss, key=lambda x: x.stat().st_mtime):
    st = s.stat()
    print("    %-24s %8.1fM tok · mtime %s"
          % (s.name, st.st_size / 2 / 1e6, time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime))))
print("\n  表内值 / 原始 = %.3f" % (prof[p].get("masked_tokens", 0) / (sum(s.stat().st_size for s in ss) / 2)))

print("\n=== 所有 profile：表内 masked 占原始的比例（只列 <0.5 的）===")
print("  %-18s %12s %12s %8s" % ("profile", "表内masked", "原始token", "比例"))
for p, mt, n, newest, raw in sorted(rows, key=lambda r: (r[1] / r[4] if r[1] and r[4] else 9)):
    if not mt or not raw:
        continue
    ratio = mt / raw
    if ratio < 0.5:
        print("  %-18s %10.1fM %12.1fM %8.3f" % (p, mt / 1e6, raw / 1e6, ratio))
