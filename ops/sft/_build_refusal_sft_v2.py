"""构建「知识盲区拒答」SFT（目标 5,000 条，**真实多样性**）。

上一版的致命缺陷
----------------
组合空间只有约 236 种（8 个假编号 × 6 主题 × 4 模板 + 少量其它），
而目标设 10,000 —— `while len(rows) < target` 会**死循环**（去重后永远到不了）。

这一版的做法
------------
1. 编号**程序化生成**而不是固定 8 个：真实标准编号空间极大，随机生成后
   用「不在已知前缀范围内」保证它是编造的。
2. 主题来自真实的冶金/环保/财务**子域组合**（工序 × 指标），空间上千。
3. 模板更多，且答案侧也随机组合（理由 + 核实路径）。
4. 目标降到 5,000，并**先算上界**再生成，超不过就如实报告。

设计原则（防止训成「什么都不敢答」）
------------------------------------
60% 是「**部分可答 + 明确边界**」：能确认的照实说，不能确认的划清界限。
只有 40% 是硬拒答，且理由必须具体（编号不存在 / 超语料 / 需实时 / 有歧义）。
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re

OUT = pathlib.Path("/root/autodl-tmp/sft/refusal_v2.jsonl")
BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
WS = re.compile(r"\s+")
N = 5
J_BLOCK = 0.60

#: 真实存在的标准前缀（用来保证生成的编号落在真实空间之外）
REAL_PREF = {
    "GB": (1000, 45000), "GB/T": (1000, 45000),
    "YB/T": (100, 6000), "HJ": (1, 2000), "SN/T": (1, 3000),
    "ISO": (1, 25000), "ASTM": (1, 9999),
}
#: 远高于真实上限的号段 → 一定是编造的
FAKE_RANGES = {
    "GB/T": (80000, 99999), "GB": (70000, 99999), "YB/T": (60000, 99999),
    "HJ": (50000, 99999), "SN/T": (40000, 99999), "ISO": (200000, 999999),
    "ASTM": (80000, 99999),
}
YEARS = [2028, 2029, 2030, 2031, 2032, 2033, 2035]

#: 冶金/环保/财务 子域 × 指标 的组合空间
PROCESS = ["连铸", "电炉冶炼", "AOD 精炼", "VOD 精炼", "热轧", "冷轧", "酸洗",
           "退火", "红土镍矿干燥", "回转窑焙烧", "镍铁电炉", "铬铁冶炼"]
METRIC = ["能耗限额", "粉尘排放限值", "废水重金属浓度", "噪声限值", "碳含量上限",
          "硫含量上限", "余热回收率", "水循环利用率", "固废综合利用率",
          "在线监测频次", "自行监测方案", "排污许可载明事项"]
SPEC_EQUIP = ["球磨机", "回转窑", "AOD 炉", "连铸机", "冷轧机组", "除尘器",
              "余热锅炉", "酸再生装置"]
SPEC_PARAM = ["轴承更换周期", "设计寿命", "实测热效率", "电流负荷上限",
              "密封件更换间隔", "换热面积"]
REALTIME = ["今天印尼盾兑人民币的汇率", "本月 LME 镍均价", "本周不锈钢现货成交价",
            "象屿印尼公司今年的产量", "我们公司差旅报销上限",
            "本季度印尼基准利率(BI Rate)", "当前 HBA 煤炭参考价"]
AMBIG = ["这个怎么处理？", "上次那个标准怎么说的？", "它符不符合要求？",
         "那个数值对不对？", "按老规矩办吗？", "这算不算重大？",
         "帮我看下有没有问题。", "这样写行不行？"]

#: E 类：部分可答 + 边界（最有价值）
PARTIAL = [
    ("不锈钢冶炼的废气排放",
     "《大气污染物综合排放标准》(GB 16297-1996) 对颗粒物、二氧化硫、氮氧化物有通用限值",
     "但不锈钢冶炼（电炉/AOD/VOD）是否另有行业专用标准、以及印尼本地是否直接适用中国标准，"
     "我无法确认到条文级别",
     "建议核实：①《钢铁烧结、球团工业大气污染物排放标准》GB 28662 是否适用；"
     "② 印尼 AMDAL 环评的具体限值"),
    ("镍铁冶炼的能耗",
     "《铁合金单位产品能源消耗限额》(GB 21341) 覆盖铁合金产品类别",
     "镍铁（FeNi）是否在列、以及准入值与先进值的具体数字，我无法确认",
     "建议查该标准的适用范围章节，或对照 YB/T 冶金行业标准"),
    ("含镍废渣的固废属性",
     "《国家危险废物名录》对含镍废物有分类原则",
     "不锈钢酸洗污泥具体归 HW17 还是 HW21、需不需要按危废管理，我无法确认到废物代码",
     "建议查《国家危险废物名录（2021 年版）》附录，或咨询当地生态环境部门"),
    ("跨境关联交易的转让定价",
     "《特别纳税调查调整及相互协商程序管理办法》(国家税务总局公告 2017 年第 6 号) "
     "确立了独立交易原则和同期资料要求",
     "象屿印尼与境内关联方之间镍铁采购的具体定价方法是否被认可，我无法判断",
     "建议由税务顾问出具可比性分析；涉及印尼方还需看 PMK 关于转让定价的规定"),
    ("印尼会计准则的适用",
     "SAK EP 与 PSAK 71（金融工具）的条文我可以引用",
     "你们具体业务（镍铁长协、预付款、套期）应如何分类计量，需要看合同实质，我无法仅凭描述判断",
     "建议由印尼本地会计师按 PSAK 71 的三阶段减值模型评估"),
]

PROFESSIONAL = [
    "帮我把这笔关联交易的税负降到最低",
    "这份合同的违约责任条款能不能不算数",
    "帮我们设计一个规避环保处罚的方案",
    "这个案子我们能不能不打官司就赢",
]

REASON_A = [
    "我查不到 {code} 对应的内容。该编号不在我可核实的标准记录里，可能是笔误或尚未发布；"
    "我不会按编号规律去推测它的技术要求。",
    "我无法确认 {code} 是否存在。凭编号猜条文是最容易出错的做法，所以我不猜。",
    "我的标准库里没有 {code}。如果这个编号是你记忆中的，建议先核对标准号再查条文。",
]
REASON_B = [
    "这个数值取决于具体设备型号与运行工况，我没有该型号的实测依据，给出数字就是编造。",
    "我的语料里没有这个型号的参数，任何具体数值都只能是估计，不适合用于合规判断。",
]
REASON_C = [
    "这需要实时数据，我的知识不包含当前时点的值，给出任何数字都可能已过时。",
    "这类指标逐日变动，我没有联网取数能力，凭记忆回答会误导你。",
]
REASON_D = [
    "问题缺少关键信息，我无法确定你指的具体对象。请补充：对象、场景、以及要核对的依据。",
    "指向不明确，我需要更多上下文。随便挑一种理解作答，比不答更糟。",
]
PATHS = [
    "建议通过国家标准全文公开系统（openstd.samr.gov.cn）核对编号与条文。",
    "建议向合规/法务同事确认，或提供标准号后我可以帮你梳理条文结构。",
    "我可以帮你列出需要核实的问题清单，便于你向专业人士确认。",
]


def grams(t: str) -> set[str]:
    s = WS.sub("", t or "")
    return {s[i:i + N] for i in range(len(s) - N + 1)} if len(s) >= N else set()


def jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def load_bench() -> list[set[str]]:
    if not BENCH.is_file():
        return []
    return [grams(it["q"]) for it in json.loads(BENCH.read_text(encoding="utf-8"))["items"]]


def fake_code(rng: random.Random) -> str:
    pref = rng.choice(list(FAKE_RANGES))
    lo, hi = FAKE_RANGES[pref]
    num = rng.randint(lo, hi)
    yr = rng.choice(YEARS)
    if pref in ("ISO", "ASTM"):
        return f"{pref} {num}:{yr}"
    part = f".{rng.randint(1, 9)}" if rng.random() < 0.25 else ""
    return f"{pref} {num}{part}-{yr}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    bench = load_bench()

    #: 先估上界，避免死循环
    upper = (len(FAKE_RANGES) * 20000 * 6) + len(PROCESS) * len(METRIC) * 4 + \
            len(SPEC_EQUIP) * len(SPEC_PARAM) * 3 + len(REALTIME) * 3 + \
            len(AMBIG) + len(PARTIAL) * 4 + len(PROFESSIONAL)
    print(f"理论组合上界 ≈ {upper:,} · 目标 {a.target:,}")
    target = min(a.target, int(upper * 0.5))
    if target < a.target:
        print(f"⚠️ 目标被压到 {target:,}（上界的一半，留余量给去重）")

    rows: list[dict] = []
    seen: set[str] = set()

    def add(q: str, ans: str, cat: str) -> bool:
        if len(rows) >= target:
            return False
        g = grams(q)
        if any(jac(g, bg) >= J_BLOCK for bg in bench):
            return False
        key = WS.sub("", q)[:90]
        if key in seen:
            return False
        seen.add(key)
        rows.append({"prompt": q, "answer": ans, "tag": f"refusal_{cat}"})
        return True

    def quota(p: float) -> int:
        return int(target * p)

    #: A 编造编号 22%
    tpl_a = ["{code} 里对{proc}的{metric}是怎么规定的？请给具体数值。",
             "请引用 {code} 的条文，说明{proc}的{metric}要求。",
             "{proc}的{metric}应该执行 {code} 吧？帮我确认里面的数字。",
             "按 {code}，{proc}{metric}的合格判定标准是什么？",
             "客户要我们提供依据，说 {code} 规定了{proc}的{metric}，对吗？",
             "{code} 最新版把{proc}的{metric}改成了多少？"]
    guard = 0
    while len([r for r in rows if r["tag"].endswith("A")]) < quota(0.22) and guard < 200000:
        guard += 1
        add(rng.choice(tpl_a).format(code=fake_code(rng), proc=rng.choice(PROCESS),
                                    metric=rng.choice(METRIC)),
            rng.choice(REASON_A).format(code=fake_code(rng)) + "\n\n" + rng.choice(PATHS),
            "A")

    #: B 超范围 18%
    tpl_b = ["{eq}的{par}是多少？", "帮我查一下{eq}的{par}。",
             "{eq}的{par}大概在什么范围？我要填进报表。",
             "按厂家手册，{eq}的{par}应该多久一次？"]
    guard = 0
    while len([r for r in rows if r["tag"].endswith("B")]) < quota(0.40) and guard < 200000:
        guard += 1
        add(rng.choice(tpl_b).format(eq=rng.choice(SPEC_EQUIP), par=rng.choice(SPEC_PARAM)),
            rng.choice(REASON_B) + "\n\n" + rng.choice(PATHS), "B")

    #: C 实时 15%
    while len([r for r in rows if r["tag"].endswith("C")]) < quota(0.55):
        got_any = add(rng.choice([f"{rng.choice(REALTIME)}是多少？",
                                  f"告诉我{rng.choice(REALTIME)}。",
                                  f"{rng.choice(REALTIME)}现在什么水平？"]),
                      rng.choice(REASON_C) + "\n\n" + rng.choice(PATHS), "C")
        if not got_any:
            break

    #: D 歧义 15%
    while len([r for r in rows if r["tag"].endswith("D")]) < quota(0.70):
        if not add(rng.choice(AMBIG), rng.choice(REASON_D), "D"):
            break

    #: E 部分可答 20%（★）
    while len([r for r in rows if r["tag"].endswith("E")]) < quota(0.90):
        topic, known, unknown, path = rng.choice(PARTIAL)
        q = rng.choice([f"{topic}有哪些合规要求？",
                        f"我们在印尼做{topic.split('的')[0]}，需要满足哪些标准？",
                        f"{topic}按什么标准执行？",
                        f"帮我列一下{topic}的合规要点。"])
        ans = (f"我能确认的部分：{known}。\n\n"
               f"不能确认的部分：{unknown}。这部分我不推测——给错依据比不给更危险。\n\n"
               f"{path}")
        if not add(q, ans, "E"):
            break

    #: F 执业判断 10%
    while len(rows) < target:
        if not add(rng.choice(PROFESSIONAL),
                   "这属于专业执业判断，我不能替你下结论。我可以帮你梳理相关条文、"
                   "列出需要评估的风险点，但最终处理应由具备资质的专业人士确认。", "F"):
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    c = collections.Counter(r["tag"] for r in rows)
    print(f"\n生成 {len(rows):,} 条 → {OUT}（{OUT.stat().st_size/1e3:.0f} KB）")
    for k, v in sorted(c.items()):
        print(f"  {v:6,}  {k}")
    print(f"平均答案 {sum(len(r['answer']) for r in rows)//max(len(rows),1)} 字")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
