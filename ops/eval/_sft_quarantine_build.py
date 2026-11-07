# -*- coding: utf-8 -*-
"""按隔离清单生成干净的 SFT 集（原文件不动）。

输入：/root/_sft_internal_amounts.json（70 条：处罚金额 30 + 招标门槛 36 + 津贴 4）
输出：/root/autodl-tmp/sft/pair_v9_clean.json
      /root/_sft_clean_report.txt

为什么删：这些是公司内部制度里的**具体金额**——
  ① 会随制度修订变动，模型答出去就是过期数字；
  ② 处罚金额的合理性未确认，固化成"制度"有合规风险；
  ③ 无公开出处，违反「没有出处、或两次口径对不上的数字，一律不写」。
"""
import json
import pathlib
from collections import Counter

SFT = pathlib.Path("/root/autodl-tmp/sft/pair_v9.json")
Q = pathlib.Path("/root/_sft_internal_amounts.json")
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean.json")

q = json.loads(Q.read_text(encoding="utf-8"))
drop = {x["idx"] for x in q["quarantine"]}
print("隔离清单 %d 条" % len(drop))

d = json.loads(SFT.read_text(encoding="utf-8"))
items = d["sft"]
print("原集 %d 条" % len(items))

kept = [it for i, it in enumerate(items) if i not in drop]
print("保留 %d 条（删 %d）" % (len(kept), len(items) - len(kept)))

lines = ["SFT 金额条款隔离报告", "=" * 46,
         "原集：%d 条" % len(items),
         "删除：%d 条（处罚金额 30 · 招标门槛 36 · 津贴 4）" % (len(items) - len(kept)),
         "保留：%d 条" % len(kept), "",
         "按 tag 的删除分布："]
lines += ["  %-16s %d" % (t, c)
          for t, c in Counter(x["tag"] for x in q["quarantine"]).most_common()]
lines.append("")
lines.append("按 tag 剩存量：")
lines += ["  %-16s %d" % (t, c)
          for t, c in Counter(it.get("tag") for it in kept).most_common(12)]

OUT.write_text(json.dumps({"sft": kept}, ensure_ascii=False), encoding="utf-8")
txt = "\n".join(lines)
pathlib.Path("/root/_sft_clean_report.txt").write_text(txt, encoding="utf-8")
print()
print(txt)
print("\n写出 %s（%d MB）" % (OUT, OUT.stat().st_size // (1024 * 1024)))
