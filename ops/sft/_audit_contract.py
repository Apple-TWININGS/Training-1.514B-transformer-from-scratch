# -*- coding: utf-8 -*-
"""审计「合同审查 / 风险识别」类任务数据。"""
import json
import pathlib
import re
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean5.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d

DIMS = {
    "合同/条款审查": r"审查.{0,6}(合同|条款)|这份合同|合同里|条款.{0,6}(有没有|是否).{0,6}(问题|风险)|帮我看看.{0,6}合同",
    "风险识别": r"有什么风险|风险点|风险在哪|存在.{0,4}风险|风险提示|识别风险",
    "逐条核对/比对": r"逐条|一条一条|比对.{0,6}(两|这)|对照.{0,6}检查|核查.{0,6}条款",
    "给出修改建议": r"怎么改|建议.{0,4}(改|修改|调整)|修改建议|应当改成|建议条款",
}
print("总 %d 条\n" % len(it))
for name, pat in DIMS.items():
    rx = re.compile(pat)
    rows = [x for x in it if rx.search(str(x.get("prompt", "")))]
    print("== %-12s **%4d 条（%.2f%%）**" % (name, len(rows), 100 * len(rows) / len(it)))
    if rows:
        print("   tag：", dict(Counter(x.get("tag") for x in rows).most_common(6)))
        for x in rows[:2]:
            print("    · [%s] P: %s" % (x.get("tag"), str(x.get("prompt", "")).replace("\n", " ")[:110]))
            print("            A: %s" % str(x.get("answer", "")).replace("\n", " ")[:110])
    print()

#: 合同类 tag 总量
CONTRACT_TAGS = ("contract_gas_legacy", "tender", "tender_legacy", "lawfirm", "lawfirm_legacy",
                 "judgement_zh", "case_court_legacy", "case_gml")
print("== 合同/招投标/判决相关 tag 总量 ==")
for t in CONTRACT_TAGS:
    n = sum(1 for x in it if x.get("tag") == t)
    print("   %-22s %d" % (t, n))
