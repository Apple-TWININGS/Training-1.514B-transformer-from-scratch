# -*- coding: utf-8 -*-
"""验证「mnbvc_clean loss 上升」是不是清洗换桶造成的（2026-11-12）

思路：清洗后的桶（mnbvc_clean / ultrafine_zh / books_zh）在 11-11 凌晨替换，
若 loss 是**换桶那一刻阶梯上升**，说明是数据变了（去掉了重复样板 → 熵变高），
不是模型退化；若换桶前后都在涨，才是真问题。
"""
import collections
import io
import json
import statistics

LOG = "/root/autodl-tmp/ckpt_31b_v2/log.jsonl"
SWITCH_STEP = 400_000        #: 11-11 02:14 左右大约在 step 40 万（按 20k tok/s 反推）
BUCKETS = ("mnbvc_clean", "ultrafine_zh", "books_zh", "math", "wiki")

rows = []
for line in io.open(LOG, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        d = json.loads(line)
    except Exception:
        continue
    if "loss" in d and d["loss"] == d["loss"]:
        rows.append(d)

print("日志字段:", list(rows[0].keys()))
print(f"step 范围 {rows[0]['step']:,} → {rows[-1]['step']:,}")

print(f"\n{'桶':<16}{'换桶前中位':>12}{'换桶前后各 5 万步':>20}{'判定':>10}")
for b in BUCKETS:
    ds = [d for d in rows if d.get("bucket") == b]
    if not ds:
        continue
    pre = [d["loss"] for d in ds if d["step"] < SWITCH_STEP - 50_000]
    gap = [d["loss"] for d in ds if SWITCH_STEP - 50_000 <= d["step"] < SWITCH_STEP]
    post = [d["loss"] for d in ds if SWITCH_STEP <= d["step"] < SWITCH_STEP + 50_000]
    tail = [d["loss"] for d in ds if d["step"] >= SWITCH_STEP + 50_000]
    def m(v):
        return f"{statistics.median(v):.3f}" if v else "—"
    verdict = ""
    if gap and post:
        jump = statistics.median(post) - statistics.median(gap)
        verdict = f"跳变 {jump:+.3f}"
    print(f"{b:<16}{m(pre):>12}{m(gap) + ' → ' + m(post):>20}{verdict:>10}"
          f"   尾部 {m(tail)}")

#: 换桶后 mnbvc 的走势（只取最近 8 万步）
ds = [d["loss"] for d in rows if d.get("bucket") == "mnbvc_clean" and d["step"] > SWITCH_STEP]
if len(ds) > 20:
    k = len(ds) // 4
    print(f"\nmnbvc_clean 换桶后分四段中位: "
          + " · ".join(f"{statistics.median(ds[i*k:(i+1)*k]):.3f}" for i in range(4)))
