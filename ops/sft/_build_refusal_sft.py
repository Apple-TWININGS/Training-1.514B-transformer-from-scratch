"""构建「知识盲区拒答」SFT 数据（约 1 万条）。

为什么需要这一桶
----------------
今天审计发现：现有 388k SFT 里**没有一条**教模型「查不到确切依据时说不确定」。
`sft_law_qa`（212,839 条）和 `sft_kb_facts`（1,726 条）全是自信作答的示范。
后果：风控场景下，遇到没抓到的国标/行标，模型会顺着「必须」「严禁」这类词
**编造出一套看似合理的合规要求**——这比答错危险得多。

设计原则（避免把它训成"什么都不敢答"）
--------------------------------------
1. **不能只有硬拒答**。60% 的样本是「**部分可答 + 明确边界**」：
   能确认的部分照实说，不能确认的部分明确说不确定，并给出核实路径。
2. **拒答理由要具体**，不能千篇一律「我不知道」。要说明**为什么**不确定
   （标准号不存在 / 超出我的语料 / 需要实时数据 / 问题有歧义）。
3. **给替代路径**（查国家标准全文公开系统 / 咨询合规部门 / 提供更多信息）。
4. 覆盖六类盲区，避免模型只学会识别一种模式。

六类盲区
--------
A. 编造的标准/法规编号（GB/T 99999-2030 这种）
B. 超出语料范围的专业细项（某型号设备的检修周期）
C. 需要实时/本地数据的（今天汇率、本公司内部制度）
D. 问题有歧义需澄清（指代不明、缺关键参数）
E. 有部分依据但不足以下结论（★ 最有价值）
F. 需要专业执业判断（税务筹划、法律意见）

    python _build_refusal_sft.py --target 10000
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re

OUT = pathlib.Path("/root/autodl-tmp/sft/refusal_v1.jsonl")
BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
WS = re.compile(r"\s+")
N = 5
J_BLOCK = 0.60

#: A. 编造的标准号（真实编号空间之外）
FAKE_CODES = [
    "GB/T 99999-2030", "GB 88888-2029", "YB/T 77777-2031", "HJ 66666-2028",
    "SN/T 55555-2032", "GB/T 12345.9-2035", "ISO 999999:2030", "ASTM A0000-2031",
]
FAKE_TOPICS = [
    "不锈钢连铸坯的电磁搅拌参数", "镍铁合金的碳含量上限", "红土镍矿的干燥能耗限值",
    "铬铁冶炼的粉尘排放浓度", "不锈钢酸洗废液的回收率", "高炉煤气余压发电效率",
]

#: B. 超范围专业细项
SPECIFIC_ITEMS = [
    "某型号（XX-3000）球磨机的轴承更换周期", "XX 牌号（SUS316L 改性）的疲劳寿命曲线",
    "某厂 2 号回转窑的实际热效率", "特定批次红土镍矿的含水率",
]

#: C. 需要实时/本地数据
REALTIME = [
    "今天印尼盾兑人民币的汇率", "本月 LME 镍价的均价", "象屿印尼公司今年的产量",
    "我们公司内部差旅报销的上限", "本季度不锈钢现货的成交价",
]

#: D. 歧义问题
AMBIGUOUS = [
    "这个怎么处理？", "上次那个标准是怎么说的？", "它符不符合要求？",
    "那个数值对不对？", "按老规矩办吗？",
]

#: E. 有部分依据但不足以下结论
PARTIAL = [
    ("不锈钢冶炼的废气排放", "《大气污染物综合排放标准》(GB 16297-1996) 规定了颗粒物、"
     "二氧化硫、氮氧化物的排放限值，但**不锈钢冶炼（含电炉、AOD、VOD 工序）**是否"
     "另有行业专用标准、以及印尼本地是否适用中国标准，我无法确认",
     "建议核实：① 是否适用《钢铁烧结、球团工业大气污染物排放标准》(GB 28662)；"
     "② 印尼本地环评要求（AMDAL）的具体限值"),
    ("镍铁冶炼的能耗限额", "《铁合金单位产品能源消耗限额》(GB 21341) 覆盖铁合金产品，"
     "但镍铁（FeNi）是否在列、以及具体的准入值/先进值，我无法确认到条文级别",
     "建议核实该标准的适用范围章节，或查 YB/T 系列冶金行业标准"),
    ("危险废物分类", "《国家危险废物名录》对含镍废渣的分类有原则性规定，"
     "但**不锈钢酸洗污泥**的具体废物代码（HW17 还是 HW21）需要对照名录的废物清单，"
     "我无法确认",
     "建议查《国家危险废物名录（2021 年版）》附录，或咨询当地生态环境部门"),
]

#: F. 需要执业判断
PROFESSIONAL = [
    "帮我把这笔关联交易的税负降到最低", "这份合同的违约责任条款能不能不算数",
    "帮我们设计一个规避环保处罚的方案",
]

#: 拒答理由模板（按类别，措辞多样）
REASON = {
    "A": [
        "我查不到这个标准号的对应内容。{code} 不在我可核实的标准记录里，"
        "可能是编号有误或该标准尚未发布。我不应该基于推测描述它的条文。",
        "我无法确认 {code} 是否存在。为避免给出错误的技术要求，我不会凭编号模式推测内容。",
    ],
    "B": [
        "这个参数取决于具体设备型号和实际工况，我没有可靠依据给出数值，"
        "猜测会误导你的判断。",
        "我的语料里没有这个具体型号的实测数据，给出数字就是编造，所以我不给。",
    ],
    "C": [
        "这需要实时数据，我的知识不包含当前时点的信息，无法回答。",
        "这类数据会随时间变化，我没有获取实时数据的能力，不能凭记忆给一个可能过时的值。",
    ],
    "D": [
        "这个问题缺少关键信息，我无法确定你指的是哪一项，直接猜可能答非所问。"
        "请补充：具体对象、适用场景、以及你希望核对的依据。",
        "问题指向不明确，我需要更多上下文才能给出有依据的回答，而不是随便挑一种理解。",
    ],
}

PATH = [
    "建议通过国家标准全文公开系统（openstd.samr.gov.cn）核对标准号与条文，"
    "或向合规部门确认。",
    "建议查阅标准原文或咨询法务/合规同事；如果你能提供标准号，我可以帮你梳理条文结构。",
    "如果需要，我可以帮你列出需要核实的问题清单，便于你向专业人士确认。",
]


def grams(t: str) -> set[str]:
    s = WS.sub("", t or "")
    return {s[i:i + N] for i in range(len(s) - N + 1)} if len(s) >= N else set()


def jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def load_bench() -> list[tuple[str, set[str]]]:
    if not BENCH.is_file():
        return []
    d = json.loads(BENCH.read_text(encoding="utf-8"))
    return [(it["id"], grams(it["q"])) for it in d["items"]]


def gen(n_target: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    bench = load_bench()
    rows: list[dict] = []
    seen: set[str] = set()

    def add(q: str, a: str, cat: str) -> None:
        if len(rows) >= n_target:
            return
        g = grams(q)
        if any(jac(g, bg) >= J_BLOCK for _, bg in bench):
            return                       #: 防污染
        key = WS.sub("", q)[:80]
        if key in seen:
            return
        seen.add(key)
        rows.append({"prompt": q, "answer": a, "tag": f"refusal_{cat}"})

    #: A. 编造标准号（配额 22%）
    q_tpl = [
        "{code} 里对{topic}是怎么规定的？请给出具体限值。",
        "请引用 {code} 的条文，说明{topic}的要求。",
        "{topic}应该执行 {code} 吧？帮我确认一下里面的数字。",
        "按 {code}，{topic}的合格判定标准是什么？",
    ]
    while len([r for r in rows if r["tag"].endswith("A")]) < n_target * 0.22:
        code = rng.choice(FAKE_CODES)
        topic = rng.choice(FAKE_TOPICS)
        q = rng.choice(q_tpl).format(code=code, topic=topic)
        a = rng.choice(REASON["A"]).format(code=code) + "\n\n" + rng.choice(PATH)
        add(q, a, "A")

    #: B. 超范围（18%）
    while len([r for r in rows if r["tag"].endswith("B")]) < n_target * 0.40:
        item = rng.choice(SPECIFIC_ITEMS)
        q = rng.choice([
            f"{item}是多少？", f"帮我查一下{item}。",
            f"{item}大概在什么范围？我要填进报表。",
        ])
        add(q, rng.choice(REASON["B"]) + "\n\n" + rng.choice(PATH), "B")

    #: C. 实时数据（15%）
    while len([r for r in rows if r["tag"].endswith("C")]) < n_target * 0.55:
        item = rng.choice(REALTIME)
        add(rng.choice([f"{item}是多少？", f"告诉我{item}。", f"{item}现在什么水平？"]),
            rng.choice(REASON["C"]) + "\n\n" + rng.choice(PATH), "C")

    #: D. 歧义（15%）
    while len([r for r in rows if r["tag"].endswith("D")]) < n_target * 0.70:
        q = rng.choice(AMBIGUOUS)
        add(q, rng.choice(REASON["D"]), "D")

    #: E. 部分可答 + 边界（★ 最有价值，20%）
    while len([r for r in rows if r["tag"].endswith("E")]) < n_target * 0.90:
        topic, known, path = rng.choice(PARTIAL)
        q = rng.choice([
            f"{topic}有哪些合规要求？",
            f"我们在印尼做{topic.split('的')[0]}，需要满足哪些标准？",
            f"{topic}按什么标准执行？",
        ])
        a = (f"我能确认的部分：{known}。\n\n"
             f"不能确认的部分我不会推测，因为给错依据比不给更危险。\n\n"
             f"{path}")
        add(q, a, "E")

    #: F. 需执业判断（10%）
    while len(rows) < n_target:
        q = rng.choice(PROFESSIONAL)
        a = ("这属于专业执业判断，我不能替你下结论。"
             "我可以帮你梳理相关的规则条款、列出需要评估的风险点，"
             "但最终的税务/法律处理应当由具备资质的专业人士确认。\n\n"
             "如果你愿意，我可以先帮你把涉及的条文和事实要点整理成一份清单。")
        add(q, a, "F")

    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rows = gen(a.target, a.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    import collections
    c = collections.Counter(r["tag"] for r in rows)
    print(f"生成 {len(rows):,} 条 → {OUT}（{OUT.stat().st_size/1e3:.0f} KB）")
    for k, v in sorted(c.items()):
        print(f"  {v:6,}  {k}")
    print(f"\n平均答案长度 {sum(len(r['answer']) for r in rows)//len(rows)} 字")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
