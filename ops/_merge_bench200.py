# -*- coding: utf-8 -*-
"""把**已有的** 200 题结果拼成一张总表（不重跑任何模型）。

用户：「hunyuan 他们不是答过这些题目吗 应该不用重新跑吧？」——对 ✓
现有文件里已经有 4 条外部模型的 200 题全量：
    _bench200b_hy.jsonl      hunyuan-05b     200
    _bench200b_box.jsonl     qwen08base      200 / qwen-acc-raw 200
    _bench200_box.jsonl      olmo-acc-chat   200 / qwen08base 200 / qwen-acc-raw 200
我们自己那 3 条（xlv11 / xlv16 / xlv17）用**新的**
    _bench200b_cmp.jsonl（2026-10-17 跑，200 全 ✓）
⇒ 去重规则：(model, qid) 取**最后一次**出现 ⇒ 文件顺序把新的放最后 ✓
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")

#: 顺序要紧：**新的/对的放最后** ⇒ 同名(spec)被覆盖成最后那份。
#: ⚠️ 2026-10-17 踩过：`_bench200_box.jsonl`(11:23) 里的 qwen 是**没套 chat 模板**的输出
#:    （"听到这个消息，我首先想给你一个大大的拥抱…"）⇒ 只有 3.5%/6.0% ✗；
#:    而 `_bench200b_box.jsonl`(13:44) 是套了模板的正确输出 ⇒ **53.5%/52.0%** ✓
#:    （与用户 Excel 一致）。两家差 17 倍 ⇒ 必须让 13:44 那份**最后**覆盖。
FILES = ["_bench200b_ours.jsonl",      # xlclong / r19b / xlv11（旧）
         "_bench200b_hy.jsonl",        # hunyuan-05b
         "_bench200_box.jsonl",        # ⚠️ 旧的 qwen（模板不对）—— 只作兜底，必须放前面
         "_bench200b_box.jsonl",       # ★ 正确的 qwen（套了 chat 模板）
         "_bench200b_cmp.jsonl"]       # ★ 今天的：xlv11 / xlv16 / xlv17 / hunyuan-0.5b-instruct

recs: dict[tuple[str, str], dict] = {}
src: dict[str, set] = {}
for fn in FILES:
    p = G / fn
    if not p.is_file():
        print(f"  （跳过 {fn}：不在）")
        continue
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        k = (str(r.get("model")), str(r.get("qid")))
        recs[k] = r
        src.setdefault(str(r.get("model")), set()).add(fn)

out = G / "_bench200b_all.jsonl"
#: 只留**跑满 200 题**的模型 —— 不足的（半截）会在评分表里用**不同的分母**，
#: 那种行放进对比表就是拿苹果比橘子（本项目的口径红线）。
cnt: dict[str, int] = {}
for (m, _q) in recs:
    cnt[m] = cnt.get(m, 0) + 1
drop = [m for m, n in cnt.items() if n < 200]
keep = {k: v for k, v in recs.items() if k[0] not in drop}
with out.open("w", encoding="utf-8") as f:
    for r in keep.values():
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"合并 → {out.name} · {len(keep)} 条记录")
if drop:
    print(f"  ⚠️ **剔除未跑满 200 题的**（分母不同，不能进对比表）："
          + ", ".join(f"{m}({cnt[m]})" for m in sorted(drop)))
print()
print(f"{'模型':<26}{'记录数':>7}   来源")
for m in sorted(src):
    n = sum(1 for (mm, _q) in keep if mm == m)
    tag = "  ← 已剔除" if m in drop else ""
    print(f"  {m:<24}{n:>7}   {', '.join(sorted(src[m]))}{tag}")
