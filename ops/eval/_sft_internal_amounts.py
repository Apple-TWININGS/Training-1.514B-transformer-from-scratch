# -*- coding: utf-8 -*-
"""只扫公司内部文档类 tag 的金额条款，产出可执行的隔离清单。

为什么收窄：全局扫会把「行政处罚多少元」「驾考罚款」这类通用法律知识也算进去，
那是该保留的知识，不是内部制度。用户关心的是**公司自己的考核/津贴/招标金额**。
"""
import json
import pathlib
import re
from collections import Counter

SFT = "/root/autodl-tmp/sft/pair_v9.json"
TAGS = ("internal", "tender", "tender_legacy", "extractive_oss")
AMT = r"\d[\d,，．.]*(?:\.\d+)?\s*(?:—|-|~|至)?\s*\d*\s*(?:万元|元|块)"
PEN = re.compile(r"(考核|罚款|扣款|扣罚|处罚|惩处|连带考核)")
REW = re.compile(r"(津贴|奖励|补贴|奖金|激励)")
THR = re.compile(r"(合同估算价|招标控制价|预算|单项合同|万元以上|万元以下)")
PEN_AMT = re.compile(PEN.pattern + r"[^。；\n]{0,50}?" + AMT)
REW_AMT = re.compile(REW.pattern + r"[^。；\n]{0,50}?" + AMT)
THR_AMT = re.compile(THR.pattern)

d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
items = d["sft"]
tot = Counter()
sel = []
for i, it in enumerate(items):
    if it.get("tag") in TAGS:
        tot[it.get("tag")] += 1
        txt = str(it.get("prompt", "")) + "\n" + str(it.get("answer", ""))
        hits = []
        if PEN_AMT.search(txt):
            hits.append("处罚金额")
        if REW_AMT.search(txt):
            hits.append("津贴奖励金额")
        if THR_AMT.search(txt):
            hits.append("招标金额门槛")
        if hits:
            sel.append((i, it.get("tag"), "+".join(hits), txt))

print("公司内部文档类 tag 总量：", dict(tot), "合计", sum(tot.values()))
print("命中金额条款的：%d 条\n" % len(sel))
print("按 tag：", dict(Counter(t for _, t, _, _ in sel)))
print("按类型：", dict(Counter(k for _, _, k, _ in sel)))
print("按 tag×类型：", dict(Counter("%s/%s" % (t, k) for _, t, k, _ in sel).most_common(12)))

print("\n--- 处罚金额类抽样 8 条 ---")
n = 0
for i, tag, kind, txt in sel:
    if "处罚金额" not in kind:
        continue
    n += 1
    if n > 8:
        break
    m = PEN_AMT.search(txt)
    print("-" * 72)
    print("#%d [%s] 命中：%s" % (i, tag, m.group(0)[:70] if m else ""))
    print("  " + txt[:190].replace("\n", " ⏎ "))

out = {"tag_totals": dict(tot),
       "quarantine": [{"idx": i, "tag": t, "kind": k} for i, t, k, _ in sel],
       "counts": dict(Counter(k for _, _, k, _ in sel))}
pathlib.Path("/root/_sft_internal_amounts.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n清单写出 /root/_sft_internal_amounts.json（%d 条）" % len(sel))
