#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""生成心理学 SFT（用户 2026-11-08：「心理学他也得会啊」）。

为什么单独做：全库 `kb_psy` 只有 1,498 条（占 0.59%），是数据缺口不是配比问题。

三类：
  psych_concept  概念解释（禀赋效应/认知失调/锚定/损失厌恶/光环效应/沉没成本…）
  psych_org      组织与管理应用（激励、团队冲突、沟通、绩效面谈、变革阻力）
  psych_myth     常见误区辨析（心理学在大众传播里被讲错的地方）

用法：
  python ops/sft/_gen_psych.py --n 2000
"""
import argparse
import json
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _build_internal_qa2 import get_key, call   # noqa: E402

OUT = pathlib.Path("D:/_work/sft_out/sft_psych.jsonl")

EXAMPLES = {
"psych_concept": """示例1：
问：什么是禀赋效应？为什么人们卖掉自己东西时开价总比买别人的高？
答：禀赋效应指人们一旦拥有一件东西，对它的估值就会明显提高——同一只马克杯，拥有者要价往往是未拥有者出价的两倍左右。它来源于两个机制：一是损失厌恶（放弃自己已拥有的东西被体验为"损失"，而损失的痛苦大于同等收益的快乐）；二是参照点变化（拥有之后，参照点从"没有"变成"有"，卖出被编码成损失）。实务含义：谈判中让对方先"拥有"方案（试用、试点、预体验）会提高其接受度；反过来，卖方定价要警惕自己把主观估值当市场价。""",
"psych_org": """示例1：
问：车间老员工抵制新上的点检系统，说"以前都这么干也没出事"，从组织心理学角度怎么处理？
答：这是典型的变革阻力，主要来自三方面：一是损失厌恶——新流程意味着放弃熟练带来的掌控感；二是现状偏好与"幸存者偏差"（"以前没出事"忽略了基数）；三是程序公平感缺失——如果没让老员工参与设计，他们会把变革理解为"被整改"。处理顺序应该是先给信息（新系统要解决的具体事故/数据，而不是"要规范"）、再给参与（请他们指出原流程哪些环节必须保留）、后给能力支持（培训与过渡期并行运行）、最后才是考核。单靠考核推进，通常只会把抵触转为消极合规。""",
"psych_myth": """示例1：
问：网上说"人脑只用了 10%"，还有"左脑理性右脑感性"，这些说法对吗？
答：都不对。"只用了 10%"没有任何实证基础，fMRI 显示即便是简单任务也涉及广泛脑区，且脑组织代谢成本极高，进化不会保留 90% 闲置组织。"左脑理性、右脑感性"是对裂脑研究的过度简化：左右半球确实存在功能偏侧化（如语言多在左半球），但复杂任务都需要两半球协同，把人分成"左脑型/右脑型"没有科学依据。这类说法的危害在于它会变成自我设限的标签。""",
}
SPECS = {
"psych_concept": dict(n=1200, q="解释一个心理学概念：给出定义、背后的机制（1-2 个）、以及一个实务含义。250-500 字，连续叙述，不要分点。"),
"psych_org":     dict(n=500,  q="给一个真实的组织/管理场景（工厂、办公室、跨部门协作、绩效面谈、变革推进），从组织心理学角度分析并提出可执行的处置顺序。300-600 字。"),
"psych_myth":    dict(n=300,  q="辨析一个在大众传播里常被讲错的心理学说法：说清错在哪、正确的表述是什么、为什么这个误解会流传。250-500 字。"),
}


def valid(kind, a):
    if not (200 <= len(a) <= 1000):
        return False
    if kind == "psych_concept":
        return bool(re.search(r"指|是指|机制|来源|实务", a))
    if kind == "psych_org":
        return bool(re.search(r"建议|处理|顺序|首先|应该", a))
    if kind == "psych_myth":
        return bool(re.search(r"不对|并没有|误解|简化|没有科学", a))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    key = get_key()
    rng = random.Random(20261113)

    shares = {"psych_concept": 0.6, "psych_org": 0.25, "psych_myth": 0.15}
    plan = []
    for k, s in shares.items():
        plan += [k] * max(1, int(a.n * s))
    plan = plan[:a.n]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows, seen, bad = [], set(), 0
    for i, kind in enumerate(plan):
        ok = False
        for _ in range(4):
            txt = call(key, "为「心理学知识助手」造一条训练样本。类型：" + kind + "\n\n参考写法：\n"
                            + EXAMPLES[kind] + "\n\n" + SPECS[kind]["q"] +
                            "\n只输出一条新样本，严格两行「问：」「答：」，不要照抄示例的概念。")
            if "答：" not in txt:
                continue
            q, _, ans = txt.partition("答：")
            q = q.replace("问：", "").strip()
            ans = ans.strip()
            fp = re.sub(r"\s+", "", ans)[:120]
            if fp in seen:
                continue
            if valid(kind, ans):
                seen.add(fp)
                rows.append({"prompt": f"问：{q}\n答：", "answer": ans, "tag": kind})
                ok = True
                break
        if not ok:
            bad += 1
        if (i + 1) % 50 == 0:
            OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
            print("  %d/%d · 产出 %d · 失败 %d" % (i + 1, len(plan), len(rows), bad), flush=True)

    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    print("\n产出 %d 条 · 失败 %d · %s" % (len(rows), bad, OUT))


if __name__ == "__main__":
    raise SystemExit(main())
