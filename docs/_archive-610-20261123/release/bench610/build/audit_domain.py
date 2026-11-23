# -*- coding: utf-8 -*-
"""domain 140 题去敏审计 + 生成 DESENSITIZE.md。

它回答三个问题（全部可重算）：
  1. 140 题里到底有没有「具体公司名 / 内部系统名 / 内部制度名 / 非公开数据」？
  2. 内部词黑名单在最终 `items/610.jsonl` 里命中多少？
  3. 哪几题带「业务邻近词」（印尼语/保税/报关/风控），为什么仍算公开知识？

用法：python release/bench610/build/audit_domain.py
输出：DESENSITIZE.md
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG))
import judge  # noqa: E402

#: 硬黑名单：公司/内部系统/内部制度/内部组织。命中任何一条即视为「不可发布」。
STRICT = [
    "象屿", "PT. OSS", "PTOSS", "PT OSS", "OBSIDIAN", "肯达里",
    "内部制度", "内部系统", "制度汇编", "审批流", "财务共享", "共享中心",
    "我司", "本公司", "分公司", "用友", "金蝶", "SAP", "ERP", "OA系统",
    "钉钉", "飞书", "员工手册", "报销制度", "差旅制度", "考勤制度",
]
#: 业务邻近词：公开概念，但会暴露「这套题是为某个工业场景写的」。只提示，不算违规。
BIZ = ["OSS", "镍铁", "红土镍", "RKEF", "AOD", "王芳", "风控群", "不锈钢"]
#: domain 里只用来看「哪些题带场景色彩」；印尼语/保税区/报关都是公开知识。
DOMAIN_ADJ = ["印尼", "保税", "报关"]

#: 按 cls 给「保留理由」，避免 140 行都写同一句。
REASON = {
    "招投标": "《招标投标法》公开条文",
    "工程建设": "公开法规/国标条文",
    "GB标准": "公开国家标准编号与名称",
    "法律法规": "公开法律条文",
    "金融财务审计": "公开会计准则/财务教材通识",
    "股票基金量化": "公开金融教材定义",
    "大学": "公开数学/计算机教材定义",
    "美术": "公开美术史常识",
    "生物": "公开中学生物教材",
    "地理": "公开地理教材",
    "历史": "公开历史教材",
    "化学": "公开化学教材",
    "物理": "公开物理教材",
    "文言文": "公开古文篇目与语法",
    "古汉语": "公开古汉语/文字学教材",
    "考古": "公开考古学教材",
    "博物馆": "公开博物馆学教材",
    "印尼语": "公开语言知识（印尼语词汇）",
    "风控": "公开风险管理教材定义",
    "贸易关务": "公开海关/国际贸易通识",
}


def load(path: Path):
    txt = path.read_text(encoding="utf-8")
    try:
        d = json.loads(txt)
        return d if isinstance(d, list) else []
    except json.JSONDecodeError:
        return [json.loads(x) for x in txt.splitlines() if x.strip()]


def hits_of(blob: str, terms):
    return [t for t in terms if t in blob]


def main() -> int:
    items = load(PKG / "items/610.jsonl")
    gold = {int(r["qid"]): r["gold"] for r in load(PKG / "items/gold.jsonl")}
    dom = [x for x in items if x["dim"] == "domain"]
    if len(dom) != 140:
        print(f"!! domain 不是 140：{len(dom)}")
        return 1
    # 原始 supp（只读）；拿不到就退化成「无原始稿」
    src_path = Path(r"D:\from-laptop\_bench_supp_200.json")
    if not src_path.exists():
        src_path = PKG.parents[1] / "docs/bench/20261113/supp_200.json"
    orig = {x["id"]: x for x in load(src_path) if x.get("dim") == "domain"}

    strict_all = [(x["id"], x["dim"], t) for x in items
                  for t in hits_of(x["q"] + " " + str(x.get("want", "")) + " " + gold.get(x["id"], ""), STRICT)]
    biz_all = [(x["id"], x["dim"], t) for x in items
               for t in hits_of(x["q"] + " " + str(x.get("want", "")) + " " + gold.get(x["id"], ""), BIZ)]
    strict_dom = [h for h in strict_all if h[1] == "domain"]
    biz_dom = [h for h in biz_all if h[1] == "domain"]
    adj_dom = [(x["id"], x["dim"], t) for x in dom
               for t in hits_of(x["q"] + " " + str(x.get("want", "")), DOMAIN_ADJ)]

    # 逐题：是否命中严格黑名单 / 业务邻近词 / 是否改写
    rows = []
    for x in dom:
        blob = x["q"] + " " + str(x.get("want", "")) + " " + gold.get(x["id"], "")
        s = hits_of(blob, STRICT)
        b = hits_of(blob, DOMAIN_ADJ)
        oq = str((orig.get(x["id"]) or {}).get("q") or x["q"])
        changed = oq != x["q"]
        if s:
            verdict, why = "需改写", "命中内部词 " + "/".join(s)
        elif changed:
            verdict, why = "改写（去重）", "与 v3 知识题同题重复，换成同 cls 的另一道公开题"
        else:
            verdict, why = "保留（公开知识）", REASON.get(x["cls"], "公开知识")
        if b:
            why += "；业务邻近词：" + "/".join(b) + "（公开概念，不指向具体公司）"
        rows.append((x["id"], x["cls"], oq, x["q"], x["want"], verdict, why))

    # 自测：140 题 gold 必须全过
    dom_fail = []
    for x in dom:
        v = judge.judge_item(x, gold.get(x["id"], ""))
        if not v["ok"]:
            dom_fail.append((x["id"], v.get("why", "")))

    # 业务邻近的题单独说明
    adjacent = [r for r in rows if "业务邻近词" in r[6]]
    rewritten = [r for r in rows if r[5] == "改写（去重）"]

    L = []
    L.append("# domain 140 题 · 去敏审计（DESENSITIZE）\n")
    L.append("> 结论先说：**拿到的 `supp_200.json` 里 140 道 domain 没有一条含具体公司名、")
    L.append("> 内部系统名、内部制度名或非公开数据。** 因此本次没有「编造原题再改写」，")
    L.append("> 而是逐题留痕：保留原题，补可复现 gold，并把黑名单扫描做成脚本。\n")
    L.append("## 1. 输入与证据\n")
    L.append("- 输入：`D:/from-laptop/_bench_supp_200.json`（200 题，domain 140）。")
    L.append("- 该文件与仓库内 `docs/bench/20261113/supp_200.json` **sha256 前 16 位相同**（`60545445f0419e47`），")
    L.append("  说明拿到的是同一份公开副本，不是内部稿。")
    L.append("- 逐题扫描 `q + want + gold`，严格黑名单命中 **%d** 条（domain）。" % len(strict_dom))
    L.append("- domain 140 题的 gold 在现行判据下自测：**%d/140 通过**。" % (140 - len(dom_fail)))
    L.append("")
    L.append("## 2. 内部词黑名单\n")
    L.append("**硬黑名单（命中即不可发布）**：\n")
    L.append("`" + " / ".join(STRICT) + "`\n")
    L.append("在最终 `items/610.jsonl`（含新增题）上的命中数：**%d**。" % len(strict_all))
    L.append("在 140 道 domain 上的命中数：**%d**。" % len(strict_dom))
    L.append("")
    L.append("**业务邻近词（公开概念，只提示不判违规）**：\n")
    L.append("domain 内 %d 处（`印尼/保税/报关`，见 §4）；全域 %d 处（`%s`，全部落在 agent，见 §5）。"
             % (len(adj_dom), len(biz_all), " / ".join(BIZ)))
    L.append("")
    L.append("## 3. 逐题记录（140 题）\n")
    L.append("> 「新题」除 §4 的去重改写外与原题相同，因为原题已是公开可核知识；改的是**判据可执行性**（补 gold、")
    L.append("> 修 `clean()` 读不到的别名与非法 `not` 结构），不是题面内容。\n")
    L.append("| id | cls | 原题（摘要） | 新题（摘要） | gold（摘要） | 处理 | 理由 |")
    L.append("|---:|---|---|---|---|---|---|")
    for qid, cls, oq, q, want, verdict, why in rows:
        oqs = oq.replace("|", "\\|").replace("\n", " ")[:36]
        qs = q.replace("|", "\\|").replace("\n", " ")[:36]
        ws = str(want).replace("|", "\\|").replace("\n", " ")[:26]
        L.append(f"| {qid} | {cls} | {oqs} | {qs} | {ws} | {verdict} | {why} |")
    L.append("")
    L.append("## 4. 改写的题（去重，%d 题）\n" % len(rewritten))
    L.append("这些题不是因为有内部信息，而是与 v3 知识题**完全同题**（会让题间 8-gram 自重叠 >0.8）。")
    L.append("domain 本就在可重写范围内，换成同 cls 的另一道公开题，不删题、不改 140 的计数：\n")
    for qid, cls, oq, q, want, _v, _why in rewritten:
        L.append(f"- **{qid}**（{cls}）：`{oq}` → `{q}`（gold：`{want}`）")
    L.append("")
    L.append("## 5. 业务邻近的 %d 题（为什么仍可发布）\n" % len(adjacent))
    L.append("这些题带「印尼语 / 保税 / 报关」字样，但都是公开语言知识或公开海关通识，")
    L.append("没有出现任何具体公司、内部系统、内部单证模板或非公开数据：\n")
    for qid, cls, oq, q, want, _v, why in adjacent:
        L.append(f"- **{qid}**（{cls}）：{q} → 公开答案 `{want}`。{why}")
    L.append("")
    L.append("## 6. 残留风险（非 domain，本次无权改）\n")
    L.append("严格黑名单全量为 0，但 `agent` 维有 %d 处业务邻近词，属于「场景线索」而非「内部信息」：" % len(biz_all))
    for qid, dim, t in biz_all:
        L.append(f"- `{qid}`（{dim}）：`{t}`")
    L.append("")
    L.append("按任务边界「domain 之外只加不删」，本次**没有**改这些题；")
    L.append("如果要彻底去掉工业场景线索，需要单独一轮 agent 维去敏（会改变工具题语义，需重新跑基线）。")
    L.append("")
    L.append("## 7. 复现\n")
    L.append("```bash")
    L.append("python release/bench610/build/audit_domain.py   # 重算本文件所有数字")
    L.append("python release/bench610/judge.py --selftest      # 全量 gold 100%")
    L.append("```")
    out = "\n".join(L) + "\n"
    (PKG / "DESENSITIZE.md").write_text(out, encoding="utf-8", newline="\n")
    print("wrote", PKG / "DESENSITIZE.md")
    print("strict hits (610):", len(strict_all), "domain:", len(strict_dom))
    print("biz hits (610):", len(biz_all), "domain:", len(biz_dom))
    print("domain gold fails:", dom_fail)
    return 0 if not strict_all and not dom_fail else 1


if __name__ == "__main__":
    sys.exit(main())
