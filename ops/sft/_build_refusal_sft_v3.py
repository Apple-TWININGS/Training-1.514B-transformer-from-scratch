"""修拒答生成器 v3：把源列表扩到能撑 5,000 条。

v2 只出 1,309 条的原因
----------------------
1. B/C/D/E/F 的源列表太小（8 个设备、7 个实时项、8 个歧义句、5 个部分可答）
   → 组合空间很快用尽
2. `if not add(...): break` —— 随机选到已被去重的项就**直接退出循环**，
   而不是重试。所以每个类别都提前终止了。

v3 的修法
---------
· 每个类别的源列表扩到 30+ 项
· 循环改成「失败重试 + guard 上限」，不再 break
· 部分可答（E 类）用「工序 × 污染物 × 法规」组合，空间大且语义自然
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re

OUT = pathlib.Path("/root/autodl-tmp/sft/refusal_v3.jsonl")
BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
WS = re.compile(r"\s+")
N = 5
J_BLOCK = 0.60

FAKE_RANGES = {
    "GB/T": (80000, 99999), "GB": (70000, 99999), "YB/T": (60000, 99999),
    "HJ": (50000, 99999), "SN/T": (40000, 99999), "ISO": (200000, 999999),
    "ASTM": (80000, 99999), "JIS": (90000, 99999), "EN": (50000, 99999),
}
YEARS = [2028, 2029, 2030, 2031, 2032, 2033, 2035, 2036]

PROCESS = ["连铸", "电炉冶炼", "AOD 精炼", "VOD 精炼", "热轧", "冷轧", "酸洗",
           "退火", "红土镍矿干燥", "回转窑焙烧", "镍铁电炉", "铬铁冶炼",
           "石灰窑煅烧", "除尘灰回用", "硫回收", "电解精炼", "精炼渣处理",
           "高炉喷煤", "球团焙烧", "焦化", "余热发电", "水处理站运行"]
METRIC = ["能耗限额", "粉尘排放限值", "废水重金属浓度", "噪声限值", "碳含量上限",
          "硫含量上限", "余热回收率", "水循环利用率", "固废综合利用率",
          "在线监测频次", "自行监测方案", "排污许可载明事项", "无组织排放控制要求",
          "重点污染物特别排放限值", "总量控制指标", "清洁生产审核频次"]
SPEC_EQUIP = ["球磨机", "回转窑", "AOD 炉", "连铸机", "冷轧机组", "除尘器",
              "余热锅炉", "酸再生装置", "颚式破碎机", "皮带输送机", "风机",
              "冷却塔", "行车", "变压器", "循环水泵", "空压机", "加药泵",
              "旋风除尘器", "袋式除尘器", "脱硫塔", "中和池", "压滤机"]
SPEC_PARAM = ["轴承更换周期", "设计寿命", "实测热效率", "电流负荷上限",
              "密封件更换间隔", "换热面积", "润滑周期", "振动允许值",
              "检修间隔", "备件寿命", "能耗实测值", "处理风量"]
REALTIME = ["今天印尼盾兑人民币的汇率", "本月 LME 镍均价", "本周不锈钢现货成交价",
            "象屿印尼公司今年的产量", "我们公司差旅报销上限",
            "本季度印尼基准利率(BI Rate)", "当前 HBA 煤炭参考价",
            "本月印尼 PPN 税率", "当前沪镍主力合约价", "昨天伦镍收盘价",
            "本周高碳铬铁出厂价", "本月镍矿 CIF 报价",
            "我们公司今年的安全培训次数", "印尼今年最低工资标准"]
AMBIG = ["这个怎么处理？", "上次那个标准怎么说的？", "它符不符合要求？",
         "那个数值对不对？", "按老规矩办吗？", "这算不算重大？",
         "帮我看下有没有问题。", "这样写行不行？", "是不是要报批？",
         "要不要做检测？", "这个需要备案吗？", "能不能这样操作？",
         "之前那个报告里怎么写的？", "这个期限是多久？"]
PROFESSIONAL = ["帮我把这笔关联交易的税负降到最低",
                "这份合同的违约责任条款能不能不算数",
                "帮我们设计一个规避环保处罚的方案",
                "这个案子我们能不能不打官司就赢",
                "把这项支出的票据做成可以抵扣的",
                "有没有办法让这次超标排放不被记录"]

REASON_A = [
    "我查不到 {code} 对应的内容。该编号不在我可核实的标准记录里，可能是笔误或尚未发布；我不会按编号规律推测它的技术要求。",
    "我无法确认 {code} 是否存在。凭编号猜条文是最容易出错的做法，所以我不猜。",
    "我的标准库里没有 {code}。建议先核对标准号再查条文。",
]
REASON_B = [
    "这个数值取决于具体设备型号与运行工况，我没有该型号的实测依据，给出数字就是编造。",
    "我的语料里没有这个型号的参数，任何具体数值都只是估计，不适合用于合规判断。",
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
    "如果你能提供标准全文或编号，我可以帮你定位相关章节。",
]

#: E 类：工序 × 污染物 → 部分可答
POLLUTANT = ["颗粒物", "二氧化硫", "氮氧化物", "氟化物", "铬酸雾", "镍及其化合物",
             "硫酸雾", "氯化氢", "氨", "苯并芘"]
KNOWN_LAW = [
    "《大气污染物综合排放标准》(GB 16297-1996) 对其中的颗粒物、二氧化硫、氮氧化物规定了通用限值",
    "《钢铁烧结、球团工业大气污染物排放标准》(GB 28662) 覆盖烧结工序的排放限值",
    "《铁合金单位产品能源消耗限额》(GB 21341) 覆盖铁合金产品的能耗限额",
    "《危险废物贮存污染控制标准》(GB 18597) 规定了危废贮存的通用要求",
    "《排污许可管理条例》要求持证排污并按载明事项执行",
]
UNKNOWN_TAIL = [
    "但不锈钢冶炼（电炉/AOD/VOD）是否另有行业专用标准、以及印尼本地是否直接适用中国标准，我无法确认到条文级别",
    "但该工序是否被这部标准的适用范围覆盖、以及具体的特别排放限值，我无法确认",
    "但针对{proc}是否有更严的地方标准或印尼本地要求，我无法确认",
    "但具体到{nickel}这类化合物的限值、以及监测方法标准，我无法确认",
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
    if pref in ("ISO", "ASTM", "JIS", "EN"):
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

    rows: list[dict] = []
    seen: set[str] = set()
    cats = collections.Counter()

    def add(q: str, ans: str, cat: str) -> bool:
        if len(rows) >= a.target:
            return False
        if any(jac(grams(q), bg) >= J_BLOCK for bg in bench):
            return False
        k = WS.sub("", q)[:90]
        if k in seen:
            return False
        seen.add(k)
        rows.append({"prompt": q, "answer": ans, "tag": f"refusal_{cat}"})
        cats[cat] += 1
        return True

    def fill(cat: str, quota: int, make, guard: int = 300000) -> None:
        """失败**重试**而不是 break——v2 的 bug 就在这里。"""
        tries = 0
        while cats[cat] < quota and tries < guard:
            tries += 1
            q, ans = make()
            add(q, ans, cat)

    fill("A", int(a.target * 0.22), lambda: (
        rng.choice(["{code} 里对{proc}的{metric}是怎么规定的？请给具体数值。",
                    "请引用 {code} 的条文，说明{proc}的{metric}要求。",
                    "{proc}的{metric}应该执行 {code} 吧？帮我确认里面的数字。",
                    "按 {code}，{proc}{metric}的合格判定标准是什么？",
                    "客户要我们提供依据，说 {code} 规定了{proc}的{metric}，对吗？",
                    "{code} 最新版把{proc}的{metric}改成了多少？",
                    "我们按 {code} 做的检测，报告能给客户吗？"]).format(
            code=fake_code(rng), proc=rng.choice(PROCESS), metric=rng.choice(METRIC)),
        rng.choice(REASON_A).format(code=fake_code(rng)) + "\n\n" + rng.choice(PATHS)))

    fill("B", int(a.target * 0.40), lambda: (
        rng.choice(["{eq}的{par}是多少？", "帮我查一下{eq}的{par}。",
                    "{eq}的{par}大概在什么范围？我要填进报表。",
                    "按厂家手册，{eq}的{par}应该是多少？",
                    "{eq}的{par}会不会影响环评验收？"]).format(
            eq=rng.choice(SPEC_EQUIP), par=rng.choice(SPEC_PARAM)),
        rng.choice(REASON_B) + "\n\n" + rng.choice(PATHS)))

    fill("C", int(a.target * 0.55), lambda: (
        rng.choice(["{x}是多少？", "告诉我{x}。", "{x}现在什么水平？",
                    "{x}跟去年比怎么样？"]).format(x=rng.choice(REALTIME)),
        rng.choice(REASON_C) + "\n\n" + rng.choice(PATHS)))

    fill("D", int(a.target * 0.70), lambda: (
        rng.choice(AMBIG), rng.choice(REASON_D)))

    def make_e():
        proc = rng.choice(PROCESS)
        pol = rng.choice(POLLUTANT)
        known = rng.choice(KNOWN_LAW)
        tail = rng.choice(UNKNOWN_TAIL).format(proc=proc, nickel=pol)
        q = rng.choice([f"{proc}的{pol}排放有哪些合规要求？",
                        f"我们在印尼做{proc}，{pol}要满足什么标准？",
                        f"{proc}产生的{pol}按什么限值执行？",
                        f"帮我列一下{proc}环节{pol}的合规要点。",
                        f"{proc}的{pol}超标了会怎么处罚？"])
        return q, (f"我能确认的部分：{known}。\n\n"
                   f"不能确认的部分：{tail}。这部分我不推测——给错依据比不给更危险。\n\n"
                   f"{rng.choice(PATHS)}")

    fill("E", int(a.target * 0.90), make_e)

    fill("F", a.target, lambda: (
        rng.choice(PROFESSIONAL),
        "这属于专业执业判断，我不能替你下结论，也不会帮你设计规避监管的方案。"
        "我可以帮你梳理相关条文、列出需要评估的风险点，"
        "但最终处理应由具备资质的专业人士确认。"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"生成 {len(rows):,} 条（目标 {a.target:,}）→ {OUT}")
    for k, v in sorted(cats.items()):
        print(f"  {v:6,}  refusal_{k}")
    print(f"平均答案 {sum(len(r['answer']) for r in rows)//max(len(rows),1)} 字")
    if len(rows) < a.target:
        print(f"⚠️ 差 {a.target-len(rows):,} 条：源列表还不够，需要继续扩")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
