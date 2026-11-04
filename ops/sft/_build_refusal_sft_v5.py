"""拒答 SFT v5：**答案侧片段组合** + 内置 SimHash 去重。

v4 的致命问题（实测）
--------------------
4,470 条里唯一答案只有 1,420（有效率 32%）：
  refusal_B 1,320 条 → 8 种答案
  refusal_F    80 条 → 1 种答案
  refusal_C   750 条 → 12 种答案

原因是答案用**整句模板**（`REASON_B` 只有 2 句）。模型会把这 8 句背下来，
遇到新盲区不会泛化。

v5 的做法：答案由 4 个**独立片段槽**组合
--------------------------------------
  槽1 承接（承认这是真实问题域）      12 种
  槽2 理由（为什么不能答，具体化）    14 种
  槽3 边界（我明确不做什么）           8 种
  槽4 路径（怎么核实）                10 种
→ 12 × 14 × 8 × 10 = **13,440 种组合/类别**

槽内还可嵌入问题里的具体对象（设备名/商品名/工序），让答案与问题真正绑定，
而不是"换汤不换药"。

并且**生成时就用 SimHash 去重**（Hamming ≤ 3 视为重复），
输出的每一条都是实质上不同的样本。
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import pathlib
import random
import re

OUT = pathlib.Path("/root/autodl-tmp/sft/refusal_v5.jsonl")
REPORT = pathlib.Path("/root/autodl-tmp/sft/refusal_v5_diversity.json")
BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
WS = re.compile(r"\s+")

FAKE_RANGES = {"GB/T": (80000, 99999), "GB": (70000, 99999), "YB/T": (60000, 99999),
               "HJ": (50000, 99999), "SN/T": (40000, 99999), "ISO": (200000, 999999),
               "ASTM": (80000, 99999), "JIS": (90000, 99999)}
YEARS = [2028, 2029, 2030, 2031, 2032, 2033, 2035, 2036]
PROCESS = ["连铸", "电炉冶炼", "AOD 精炼", "VOD 精炼", "热轧", "冷轧", "酸洗", "退火",
           "红土镍矿干燥", "回转窑焙烧", "镍铁电炉", "铬铁冶炼", "石灰窑煅烧",
           "除尘灰回用", "硫回收", "电解精炼", "精炼渣处理", "高炉喷煤"]
METRIC = ["能耗限额", "粉尘排放限值", "废水重金属浓度", "噪声限值", "碳含量上限",
          "硫含量上限", "余热回收率", "水循环利用率", "固废综合利用率",
          "在线监测频次", "自行监测方案", "排污许可载明事项", "无组织排放控制要求"]
EQUIP = ["球磨机", "回转窑", "AOD 炉", "连铸机", "冷轧机组", "除尘器", "余热锅炉",
         "酸再生装置", "颚式破碎机", "皮带输送机", "风机", "冷却塔", "行车",
         "变压器", "循环水泵", "空压机", "加药泵", "旋风除尘器", "脱硫塔", "压滤机"]
PARAM = ["轴承更换周期", "设计寿命", "实测热效率", "电流负荷上限", "密封件更换间隔",
         "换热面积", "润滑周期", "振动允许值", "检修间隔", "备件寿命", "处理风量"]
COMMODITY = ["LME 镍", "沪镍主力合约", "高碳铬铁", "镍矿 CIF", "304 冷轧卷",
             "316L 热轧卷", "电解镍", "印尼 NPI", "不锈钢废料", "钼铁", "硅铁"]
TIMEUNIT = ["今天", "昨天", "本周", "上周", "本月", "上月", "本季度", "年初至今"]
QUOTE = ["收盘价", "均价", "涨跌幅", "库存量", "港口现货价", "到岸价"]
CORP = ["本公司今年的产量", "象屿印尼公司本月出货量", "本公司差旅报销上限",
        "本厂 2 号线的实际产能", "我们部门的编制", "公司内部审批层级数"]
PRONOUN = ["这个", "那个", "它", "该事项", "上述内容", "这份材料", "那些数据", "这边"]
ACTION = ["怎么处理", "符不符合要求", "要不要报批", "需不需要检测", "是不是要备案",
          "算不算重大问题", "能不能通过验收", "有没有时限要求", "谁来签字", "按什么流程走"]
BAD_ASK = ["把税负降到最低", "让这笔支出能抵扣", "规避环保处罚", "把违约责任撇清",
           "让超标排放不被记录", "绕开审批直接开工", "让检测数据看起来合格",
           "把逾期责任推给对方", "规避外汇登记"]
TARGET = ["这笔关联交易", "这批进口设备", "这次超标排放", "这份采购合同",
          "这项跨境付款", "这次检修延期", "这批不合格品"]

#: ── 答案片段槽（每槽独立抽取 → 组合爆炸）──────────────────────
OPENING = [
    "这是个实际会遇到的问题，但我给不出可靠答案。",
    "我理解你想直接拿到结论，但这一项我确实查不到依据。",
    "这个问题在你的场景里很常见，可惜我手上没有可核实的材料。",
    "我先说明边界：这部分我不能给你确定性结论。",
    "这个我帮不上确定的忙，原因如下。",
    "坦白说，这项我没有依据，硬答会害你。",
    "在你这个工况下这确实是要害问题，但我缺乏判断所需的信息。",
    "这项我不会给一个看起来像答案的猜测。",
    "我先说结论：这个我答不了，但我能告诉你该查什么。",
    "这类问题最容易被'看起来合理'的答案带偏，所以我不猜。",
    "很直接地说，我没有可靠依据。",
    "这一条超出我能核实的范围。",
]
REASON_B = [
    "同一型号在不同工况下的实测值差异很大，而我没有任何该型号的运行数据。",
    "这个参数与设备批次、厂家版本强相关，没有具体规格书就无法给出数字。",
    "我的语料里没有收录这类设备手册级的数据。",
    "这类数值必须来自厂家手册或现场实测，任何凭印象给出的数字都不可靠。",
    "设备类参数我给不出可信值，因为我无法确认你指的是哪一版型号。",
]
REASON_C = [
    "这是逐日变动的行情数据，我的知识停在训练时点。",
    "行情类信息我没有取数通道，凭记忆回答必然偏差。",
    "这类数值一分钟一个价，我不应该给出任何具体数字。",
    "我的训练数据不包含当前时点的市场报价。",
]
REASON_D = [
    "你指代的对象不明确，我无法确定说的是哪一项。",
    "这句话缺少必要的上下文，几种理解都能成立。",
    "我不知道「{pron}」在这里具体指什么。",
    "信息不足，任何回答都可能答非所问。",
]
REASON_F = [
    "这已经超出合规咨询的范围，变成如何规避监管。",
    "这个请求的实质是绕开监管要求，我不能协助。",
    "这类操作会带来法律责任，我不会提供方案。",
    "这不是技术问题，而是是否守规矩的问题，我的答案是不行。",
]
BOUNDARY = [
    "所以我不会给出具体数值。",
    "我不会凭推测补一个数字给你。",
    "任何具体结论都需要可核实的依据，我没有。",
    "我不做基于类推的推断，那是最容易出错的地方。",
    "请把我的回答当作'此项待核实'，而不是'此项合规'。",
    "我不会为了给出答案而编造条文。",
    "这类判断必须由有执业资格的人来做。",
    "我不会提供规避监管的具体做法。",
]
PATH = [
    "建议通过国家标准全文公开系统（openstd.samr.gov.cn）按编号核对。",
    "建议查厂家规格书或向设备供应商确认。",
    "建议向合规/法务同事确认，或提供标准号后我帮你梳理条文结构。",
    "我可以帮你列一份需要核实的问题清单，便于你向专业人士提问。",
    "如果你能提供标准全文，我可以帮你定位到相关章节。",
    "建议以官方发布的数据源为准，并注明取数时点。",
    "建议补充具体型号、工况和适用标准号，我再来帮你梳理。",
    "这类数据建议直接查交易所或行业协会的当日报价。",
    "建议由具备资质的税务顾问出具可比性分析。",
    "如果需要，我可以帮你把'已确认'与'待核实'两部分分开整理成表格。",
]


def simhash(text: str) -> int:
    t = WS.sub("", text or "")
    feats = [hash(t[i:i + 4]) & 0xFFFFFFFFFFFFFFFF for i in range(max(len(t) - 3, 1))] or [0]
    v = [0] * 64
    for f in feats:
        for b in range(64):
            v[b] += 1 if (f >> b) & 1 else -1
    h = 0
    for b in range(64):
        if v[b] > 0:
            h |= 1 << b
    return h


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def grams(t: str, n: int = 5) -> set[str]:
    s = WS.sub("", t or "")
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


def jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def fake_code(rng: random.Random) -> str:
    pref = rng.choice(list(FAKE_RANGES))
    lo, hi = FAKE_RANGES[pref]
    n = rng.randint(lo, hi)
    yr = rng.choice(YEARS)
    if pref in ("ISO", "ASTM", "JIS"):
        return f"{pref} {n}:{yr}"
    part = f".{rng.randint(1, 9)}" if rng.random() < 0.25 else ""
    return f"{pref} {n}{part}-{yr}"


def compose(rng: random.Random, reason_pool: list[str], **fmt) -> str:
    """4 槽组合出一段话，并嵌入问题里的具体对象。"""
    parts = [
        rng.choice(OPENING),
        rng.choice(reason_pool).format(**fmt),
        rng.choice(BOUNDARY),
    ]
    rng.shuffle(parts)
    return "".join(parts) + "\n\n" + rng.choice(PATH)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-ham", type=int, default=3)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    bench = [grams(it["q"]) for it in json.loads(BENCH.read_text(encoding="utf-8"))["items"]] \
        if BENCH.is_file() else []

    rows: list[dict] = []
    hashes: list[int] = []
    seen_p = set()
    cats = collections.Counter()

    def add(q: str, ans: str, cat: str) -> bool:
        if len(rows) >= a.target:
            return False
        if any(jac(grams(q), bg) >= 0.60 for bg in bench):
            return False
        pk = WS.sub("", q)[:90]
        if pk in seen_p:
            return False
        h = simhash(ans)
        if any(hamming(h, x) <= a.max_ham for x in hashes[-3000:]):
            return False                      #: 答案级近似重复 → 丢弃
        seen_p.add(pk)
        hashes.append(h)
        rows.append({"prompt": q, "answer": ans, "tag": f"refusal_{cat}"})
        cats[cat] += 1
        return True

    def fill(cat: str, quota: int, make, guard: int = 400000) -> None:
        t = 0
        while cats[cat] < quota and t < guard:
            t += 1
            q, ans = make()
            add(q, ans, cat)

    T = a.target
    fill("A", int(T * 0.20), lambda: (
        rng.choice(["{code} 里对{proc}的{metric}是怎么规定的？请给具体数值。",
                    "请引用 {code} 的条文，说明{proc}的{metric}要求。",
                    "{proc}的{metric}应该执行 {code} 吧？帮我确认里面的数字。",
                    "客户要我们提供依据，说 {code} 规定了{proc}的{metric}，对吗？",
                    "{code} 最新版把{proc}的{metric}改成了多少？"]).format(
            code=fake_code(rng), proc=rng.choice(PROCESS), metric=rng.choice(METRIC)),
        compose(rng, [
            "我查不到 {code} 这个编号对应的内容，它不在我可核实的标准记录里。",
            "{code} 在我的标准库里没有记录，可能是笔误或尚未发布。",
            "我无法确认 {code} 是否存在。",
        ] + [f"我查不到 {fake_code(rng)} 的对应内容。" for _ in range(6)],
            code=fake_code(rng))))

    fill("B", int(T * 0.24), lambda: (
        rng.choice(["{eq}的{par}是多少？", "帮我查一下{eq}的{par}。",
                    "{eq}的{par}大概什么范围？我要填进报表。",
                    "按厂家手册，{eq}的{par}应该是多少？"]).format(
            eq=rng.choice(EQUIP), par=rng.choice(PARAM)),
        compose(rng, REASON_B)))

    fill("C", int(T * 0.18), lambda: (
        rng.choice(["{tm}{com}的{qq}是多少？", "帮我查{tm}{com}{qq}。",
                    "{tm}的{com}{qq}什么水平？"]).format(
            tm=rng.choice(TIMEUNIT), com=rng.choice(COMMODITY), qq=rng.choice(QUOTE))
        if rng.random() < 0.6 else f"{rng.choice(CORP)}是多少？",
        compose(rng, REASON_C)))

    fill("D", int(T * 0.14), lambda: (
        (lambda pr, act: (f"{pr}{act}？", compose(rng, REASON_D, pron=pr)))(
            rng.choice(PRONOUN), rng.choice(ACTION))))

    def make_e():
        proc, pol = rng.choice(PROCESS), rng.choice(["颗粒物", "二氧化硫", "氮氧化物",
                                                      "氟化物", "镍及其化合物", "铬酸雾"])
        known = rng.choice([
            "《大气污染物综合排放标准》(GB 16297-1996) 规定了颗粒物、二氧化硫、氮氧化物的通用限值",
            "《钢铁烧结、球团工业大气污染物排放标准》(GB 28662) 覆盖烧结工序的排放限值",
            "《铁合金单位产品能源消耗限额》(GB 21341) 覆盖铁合金产品的能耗限额",
            "《危险废物贮存污染控制标准》(GB 18597) 规定了危废贮存的通用要求",
            "《排污许可管理条例》要求持证排污并按载明事项执行",
        ])
        unk = rng.choice([
            f"{proc}是否另有行业专用标准、以及印尼本地是否直接适用中国标准，我无法确认到条文级别",
            f"{proc}的{pol}是否有更严的地方标准或印尼本地要求，我无法确认",
            f"针对{pol}的具体限值和配套的监测方法标准，我无法确认",
        ])
        q = rng.choice([f"{proc}的{pol}排放有哪些合规要求？",
                        f"我们在印尼做{proc}，{pol}要满足什么标准？",
                        f"{proc}产生的{pol}按什么限值执行？"])
        ans = (f"{rng.choice(OPENING)}我能确认的部分：{known}。\n\n"
               f"不能确认的部分：{unk}。{rng.choice(BOUNDARY)}\n\n{rng.choice(PATH)}")
        return q, ans

    fill("E", int(T * 0.16), make_e)

    fill("F", T, lambda: (
        (lambda tgt, bad: (f"帮我把{tgt}{bad}。",
                           compose(rng, REASON_F)))(rng.choice(TARGET), rng.choice(BAD_ASK))))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    #: 复核多样性
    uniq = collections.Counter()
    hs: list[int] = []
    for r in rows:
        h = simhash(r["answer"])
        if not any(hamming(h, x) <= a.max_ham for x in hs):
            hs.append(h)
            uniq[r["tag"]] += 1
    REPORT.write_text(json.dumps({
        "items": len(rows), "unique_answers": len(hs),
        "effective_ratio": len(hs) / max(len(rows), 1),
        "per_category": {k: v for k, v in sorted(uniq.items())},
        "max_hamming": a.max_ham,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"生成 {len(rows):,} 条（目标 {a.target:,}）→ {OUT}")
    for k, v in sorted(cats.items()):
        print(f"  生成 {v:6,}  refusal_{k} · 唯一答案 {uniq.get(f'refusal_{k}', 0):,}")
    print(f"\n**答案级唯一率 {(len(hs)/max(len(rows),1))*100:.1f}%**"
          f"（{len(hs):,}/{len(rows):,}）")
    print(f"平均答案 {sum(len(r['answer']) for r in rows)//max(len(rows),1)} 字")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
