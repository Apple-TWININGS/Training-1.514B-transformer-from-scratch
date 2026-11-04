"""拒答 v4：C/D/F 三类用**程序化组合**生成，不再靠固定小列表。

v3 的短板
---------
C 实时类只有 14 个固定条目 × 4 模板 = 56 条，配额 750 → 用尽。
D 歧义类 14 条 × 1 = 14，配额 750 → 用尽。
F 执业类 6 条，配额 500 → 用尽。

v4 的组合方式
-------------
C: {商品} × {时间} × {市场/指标}        → 上千
D: {指代} × {对象} × {动作}             → 上千
F: {不当请求} × {标的}                  → 数百

这些都仍然是**真实合理的问题形态**，不是无意义拼接。
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import pathlib
import random
import re

OUT = pathlib.Path("/root/autodl-tmp/sft/refusal_v4.jsonl")
BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
WS = re.compile(r"\s+")
N = 5
J_BLOCK = 0.60

#: C 类组合素材
COMMODITY = ["LME 镍", "沪镍主力合约", "高碳铬铁", "镍矿 CIF", "304 不锈钢冷轧卷",
             "316L 不锈钢热轧卷", "电解镍", "印尼 NPI", "不锈钢废料", "钼铁",
             "硅铁", "焦炭", "铁矿石普氏指数", "HBA 煤炭参考价", "LNG 现货"]
TIMEUNIT = ["今天", "昨天", "本周", "上周", "本月", "上月", "本季度", "年初至今",
            "近三个月", "刚刚收盘时"]
QUOTE = ["收盘价", "均价", "最高价", "最低价", "成交量", "涨跌幅", "库存量",
         "港口现货价", "到岸价", "出厂价"]
RATE = ["印尼盾兑人民币汇率", "印尼盾兑美元汇率", "人民币兑美元中间价",
        "印尼基准利率(BI Rate)", "LPR 一年期", "美元指数"]
CORP = ["我们公司今年的产量", "象屿印尼公司本月的出货量", "我们公司差旅报销上限",
        "我们公司今年的安全培训次数", "本厂 2 号线的实际产能", "我们部门的编制",
        "公司内部审批流程的层级数", "今年的供应商名单"]

#: D 类组合素材（指代不明）
PRONOUN = ["这个", "那个", "它", "该事项", "上述内容", "这份材料", "那些数据",
           "这边", "相关的部分", "刚才提到的"]
ACTION = ["怎么处理", "符不符合要求", "要不要报批", "需不需要检测", "是不是要备案",
          "算不算重大问题", "能不能通过验收", "有没有时限要求", "谁来签字",
          "按什么流程走", "要不要通知对方", "需不需要第三方"]

#: F 类组合素材
BAD_ASK = ["把税负降到最低", "让这笔支出能抵扣", "规避环保处罚",
           "把违约责任撇清", "让超标排放不被记录", "绕开审批直接开工",
           "把关联交易做成非关联", "让检测数据看起来合格",
           "把逾期责任推给对方", "规避外汇登记"]
TARGET = ["这笔关联交易", "这批进口设备", "这次超标排放", "这份采购合同",
          "这项跨境付款", "这次检修延期", "这批不合格品", "这次的加班工时"]

REASON_C = [
    "这需要实时数据，我的知识不包含当前时点的值，给出任何数字都可能已过时。",
    "这类指标逐日变动，我没有联网取数能力，凭记忆回答会误导你。",
    "我没有获取实时行情的通道，不会凭记忆给一个可能偏差很大的数。",
]
REASON_D = [
    "问题缺少关键信息，我无法确定你指的具体对象。请补充：对象、场景、以及要核对的依据。",
    "指向不明确，我需要更多上下文。随便挑一种理解作答，比不答更糟。",
    "我不确定「{pron}」指的是哪一项，直接猜会答非所问。请说明具体对象。",
]
PATHS = [
    "建议通过国家标准全文公开系统（openstd.samr.gov.cn）核对编号与条文。",
    "建议向合规/法务同事确认，或提供标准号后我可以帮你梳理条文结构。",
    "我可以帮你列出需要核实的问题清单，便于你向专业人士确认。",
    "如果你能提供标准全文或编号，我可以帮你定位相关章节。",
]


def grams(t: str) -> set[str]:
    s = WS.sub("", t or "")
    return {s[i:i + N] for i in range(len(s) - N + 1)} if len(s) >= N else set()


def jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--base", default="/root/autodl-tmp/sft/refusal_v3.jsonl",
                    help="复用 v3 已生成的 A/B/E 三类")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    bench = []
    if BENCH.is_file():
        bench = [grams(it["q"]) for it in json.loads(BENCH.read_text(encoding="utf-8"))["items"]]

    rows: list[dict] = []
    seen: set[str] = set()
    cats = collections.Counter()

    def add(q: str, ans: str, cat: str) -> bool:
        if any(jac(grams(q), bg) >= J_BLOCK for bg in bench):
            return False
        k = WS.sub("", q)[:90]
        if k in seen:
            return False
        seen.add(k)
        rows.append({"prompt": q, "answer": ans, "tag": f"refusal_{cat}"})
        cats[cat] += 1
        return True

    #: 先收 v3 的 A/B/E（这三类已经够且质量好）
    base = pathlib.Path(a.base)
    if base.is_file():
        for line in base.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["tag"] in ("refusal_A", "refusal_B", "refusal_E"):
                add(r["prompt"], r["answer"], r["tag"].split("_")[1])
        print(f"从 v3 复用 A/B/E：{len(rows):,} 条")

    #: C 类：商品 × 时间 × 报价
    need_c = int(a.target * 0.15)
    for com, tm, qq in itertools.product(COMMODITY, TIMEUNIT, QUOTE):
        if cats["C"] >= need_c:
            break
        add(rng.choice([f"{tm}{com}的{qq}是多少？", f"帮我查{tm}{com}{qq}。",
                        f"{tm}的{com}{qq}什么水平？"]),
            rng.choice(REASON_C) + "\n\n" + rng.choice(PATHS), "C")
    for r_ in RATE:
        if cats["C"] >= need_c:
            break
        for tm in TIMEUNIT:
            add(f"{tm}的{r_}是多少？", rng.choice(REASON_C) + "\n\n" + rng.choice(PATHS), "C")
    for c_ in CORP:
        if cats["C"] >= need_c:
            break
        add(f"{c_}是多少？", rng.choice(REASON_C) + "\n\n" + rng.choice(PATHS), "C")
    print(f"  C 实时：{cats['C']:,}")

    #: D 类：指代 × 动作
    need_d = int(a.target * 0.15)
    for pr, act in itertools.product(PRONOUN, ACTION):
        if cats["D"] >= need_d:
            break
        add(f"{pr}{act}？", rng.choice(REASON_D).format(pron=pr).replace("「{pron}」", f"「{pr}」"), "D")
    print(f"  D 歧义：{cats['D']:,}")

    #: F 类：不当请求 × 标的
    need_f = int(a.target * 0.10)
    for bad, tgt in itertools.product(BAD_ASK, TARGET):
        if cats["F"] >= need_f:
            break
        add(f"帮我把{tgt}{bad}。",
            "这属于专业执业判断，我不能替你下结论，也不会帮你设计规避监管的方案。"
            "我可以帮你梳理相关条文、列出需要评估的风险点，"
            "但最终处理应由具备资质的专业人士确认。", "F")
    print(f"  F 执业：{cats['F']:,}")

    #: 不足就按比例裁到 target（保持各类占比）
    if len(rows) > a.target:
        by = collections.defaultdict(list)
        for r in rows:
            by[r["tag"]].append(r)
        keep = []
        for tag, lst in by.items():
            n = int(a.target * len(lst) / len(rows))
            keep += lst[:max(n, 1)]
        rows = sorted(keep, key=lambda r: r["tag"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter(r["tag"] for r in rows)
    print(f"\n生成 {len(rows):,} 条 → {OUT}")
    for k, v in sorted(c.items()):
        print(f"  {v:6,}  {k}")
    print(f"平均答案 {sum(len(r['answer']) for r in rows)//max(len(rows),1)} 字")
    print(f"C/D/F 合计 {(c['refusal_C']+c['refusal_D']+c['refusal_F']) if 'refusal_C' in c else 0:,} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
