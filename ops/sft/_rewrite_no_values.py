#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""把含工艺参数的问答改写成"无数值版"（用 DeepSeek 重写，而不是机械替换）。

为什么不用正则替换：机械替换只认得「数字+单位」，漏掉比值型参数
（Ni 品位 1.5、Fe/Ni 6~10、SiO2/MgO 1.8~2.2），且会把句子换坏
（「温度约为按工艺规程规定的范围」）。LLM 重写能保留流程与原理、自然表达。

输入：D:/_work/sft_out/sft_internal_v2_final_raw.jsonl
输出：D:/_work/sft_out/sft_internal_v2_final_novalue.jsonl（重写版）
      D:/_work/sft_out/report_rewrite.md
"""
import json
import pathlib
import re
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _build_internal_qa2 import get_key, call, strip_amounts   # noqa: E402

RAW = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final_raw.jsonl")
OUT = pathlib.Path("D:/_work/sft_out/sft_internal_v2_final_novalue.jsonl")
REP = pathlib.Path("D:/_work/sft_out/report_rewrite.md")

#: 任何「数字 + 工艺单位」或「比值型参数」都算含数值
NUM_U = re.compile(r"\d+(?:\.\d+)?\s*(?:℃|°C|%|％|V|A|kW|mm|m|吨|t|小时|h|转|分|倍)")
RATIO = re.compile(r"(?:Ni|Fe\s*/\s*Ni|SiO2\s*/\s*MgO|MgO|Cr|C)\s*(?:品位|含量)?\s*"
                   r"(?:在|为|约|希望)?\s*\d+(?:\.\d+)?")
RANGE = re.compile(r"\d+(?:\.\d+)?\s*[-–~～至]\s*\d+(?:\.\d+)?")


def needs(v: str) -> bool:
    return bool(NUM_U.search(v) or RATIO.search(v) or RANGE.search(v))


PROMPT = """下面是一段公司内部技术材料的问答，答案里含有**具体工艺数值**（温度、配比、品位、电压、尺寸等）。
请**改写这段答案**，要求：
1. **删掉所有具体数值**，改成定性表述（例如「焙砂温度在工艺规程规定的范围内」「Ni 品位需达到冶炼要求」「Fe/Ni 比控制在适宜区间」）；
2. **保留全部流程、设备、原理、职责与判据方向**，不要删信息点，不要缩成一句话；
3. 保持 300–800 字、连续叙述、引用依据编号（如「按材料第 2.5 部分」）；
4. 不要出现任何金额、罚款、津贴；
5. 只输出改写后的答案正文，不要输出「答：」前缀，不要解释。

原答案：
%s"""


def main() -> int:
    key = get_key()
    rows = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("读入 %d 条" % len(rows), flush=True)
    hit = [i for i, r in enumerate(rows) if needs(r["answer"])]
    print("含数值需改写：%d 条" % len(hit), flush=True)

    changed = 0
    for n, i in enumerate(hit):
        r = rows[i]
        new = call(key, PROMPT % r["answer"][:3000])
        new = strip_amounts((new or "").strip())
        if len(new) < 250:
            print("  #%d 改写失败/过短（%d 字），保留原答案并标记" % (i, len(new)), flush=True)
            r["rewrite"] = "failed"
            continue
        r["answer_raw_len"] = len(r["answer"])
        r["answer"] = new
        r["rewrite"] = "ok"
        changed += 1
        if (n + 1) % 5 == 0:
            print("  已改写 %d/%d" % (n + 1, len(hit)), flush=True)
            OUT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                           encoding="utf-8")

    OUT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                   encoding="utf-8")
    left = [x for x in rows if needs(x["answer"])]
    out = ["# 工艺参数改写结果\n", "| 项 | 值 |\n|---|---|",
           "| 总条数 | %d |" % len(rows),
           "| 含数值需改写 | %d |" % len(hit),
           "| 改写成功 | %d |" % changed,
           "| 改写失败（保留原文并标记） | %d |" % (len(hit) - changed),
           "| **改写后仍含数值** | **%d** |" % len(left),
           "| 输出 | `%s` |" % OUT, ""]
    if left:
        out.append("## 仍含数值的样例\n")
        for x in left[:3]:
            out.append("- %s → %s" % (x["prompt"][:40].replace("\n", " "), x["answer"][:160]))
    REP.write_text("\n".join(out), encoding="utf-8")
    print("\n改写 %d 条 · 仍含数值 %d 条 · 报告 %s" % (changed, len(left), REP))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
