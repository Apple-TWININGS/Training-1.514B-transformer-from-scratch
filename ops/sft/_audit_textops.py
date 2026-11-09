# -*- coding: utf-8 -*-
"""审计四类「文本处理」能力：总结 / 翻译 / 润色 / 按指令修订。"""
import json
import pathlib
import re
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d
print("总 %d 条\n" % len(it))

DIMS = {
    "总结/摘要": r"总结|概括|摘要|归纳|提炼|要点|精简|浓缩",
    "翻译": r"翻译|译成|译为|中文翻|英译|translate|翻成",
    "润色/改写": r"润色|改写|优化表达|改得更|让它更|修饰|重写|改成.*风格",
    "按指令修订": r"修订|按.{0,6}(意见|要求|反馈).{0,6}(改|修改)|根据.{0,8}修改|改一下|调整一下",
}

for name, pat in DIMS.items():
    rx = re.compile(pat)
    rows = [x for x in it if rx.search(str(x.get("prompt", "")))]
    print("== %s：**%d 条（%.2f%%）**" % (name, len(rows), 100 * len(rows) / len(it)))
    if rows:
        print("   tag：", dict(Counter(x.get("tag") for x in rows).most_common(6)))
        #: 排除「只是提到」的：要求答案不是法条解释
        LAWY = re.compile(r"依据第|根据《|第[一二三四五六七八九十百]+条|该制度|本制度")
        real = [x for x in rows if not LAWY.search(str(x.get("answer", ""))[:200])]
        print("   剔除法条解释体后：%d 条" % len(real))
        for x in real[:2]:
            print("    · [%s] P: %s" % (x.get("tag"), str(x.get("prompt", "")).replace("\n", " ")[:100]))
            print("            A: %s" % str(x.get("answer", "")).replace("\n", " ")[:100])
    print()
