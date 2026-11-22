# -*- coding: utf-8 -*-
"""v8.14 = v8.13 + 领域(15 类) + 电脑硬件/软件/大模型知识 + 代码 + COT + 工具调用

用户口径：
  · 数学/物理 **全量**；GB 标准、财会法规 **少点**；
  · 印尼/镍铁/象屿/OSS/海关 一律不进；
  · 电脑硬件软件、代码、COT、工具调用 一起加。

配比控制（避免把「说话得体」那批冲淡）：见下方 CAPS。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

BASE = pathlib.Path("/root/autodl-tmp/sft/v8_13.jsonl")
V3 = pathlib.Path("/root/autodl-tmp/sft/v3_195k.jsonl")
DOM = pathlib.Path("/root/autodl-tmp/sft/_dom")      # 002 推来的：math_phys 全量 + 工程/招投标
TECH = pathlib.Path("/root/autodl-tmp/sft/_tech")    # 002 推来的：cs408/llm/know/code/cot/tool
GAP = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/领域补缺-20261122.jsonl")
LEET = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/leetcode-20261122.jsonl")
HTMLCODE = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/html-code-20261122.jsonl")
LLMNOTES = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/llm-notes-20261122.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_14.jsonl")

CAPS = {
    # 老 v3 里按关键词抽的（biz/know/multi）
    "gb": 6000, "finance": 4000, "subjects": 8000,
    # 002 推来的
    "tech_know": 4000, "tech_tool": 14000,
    "tech_cot": 13000, "tech_code": 7000,
}
CATS = {
    "gb": ["GB/T", "GB ", "国标", "标准号", "实施日期"],
    "finance": ["审计", "会计", "税务", "折旧", "报表", "准则", "发票"],
    "subjects": ["朝代", "条约", "王朝", "气候", "山脉", "河流", "板块", "古文", "诗词",
                 "修辞", "散文", "绘画", "音乐", "印象派", "雕塑", "细胞", "基因", "光合",
                 "化学式", "摩尔", "反应", "股票", "基金", "夏普", "回撤", "估值"],
}
BAD = ("象屿", "镍铁", "印尼", "OSS", "海关")


def load(path: pathlib.Path) -> list[dict]:
    if not path.is_file():
        print(f"  ⚠️ 缺 {path}")
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def main() -> None:
    seen: set[str] = set()
    out: list[dict] = []
    stat: dict[str, int] = {}

    def add(rows: list[dict], name: str, cap: int | None = None, tag: str | None = None) -> None:
        n = 0
        for r in rows:
            if cap is not None and n >= cap:
                break
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if len(q) < 2 or len(a) < 4 or any(k in q + a for k in BAD):
                continue
            h = hashlib.sha1(q.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            out.append({"prompt": q, "answer": a, "tag": tag or str(r.get("tag") or name)})
            n += 1
        stat[name] = n
        print(f"  {name:16s} {n:>7d}")

    print("== 底座 v8.13 ==")
    add(load(BASE), "base_v813")

    print("== 老 v3 里按类抽（GB/财会/学科）==")
    v3 = load(V3)
    v3_pool = [r for r in v3 if str(r.get("tag")) in ("biz", "know", "multi", "law", "notes")]
    for cat, ws in CATS.items():
        picked = [r for r in v3_pool if any(w in str(r.get("prompt") or "") for w in ws)]
        add(picked, cat, CAPS[cat], tag=f"dom_{cat}")

    print("== 002 推来的领域（数学物理全量 + 工程/招投标）==")
    add(load(DOM / "domain_mathphys.jsonl"), "math_phys", None)
    add(load(DOM / "domain_api.jsonl"), "engineering_bidding", None)

    print("== 002 推来的技术/代码/COT/工具 ==")
    add(load(TECH / "cs408.jsonl"), "cs408", None)
    add(load(TECH / "llm_knowledge.jsonl"), "llm_knowledge", None)
    add(load(TECH / "knowledge.jsonl"), "tech_know", CAPS["tech_know"])
    code = []
    for f in ("code_test.jsonl", "code_repo.jsonl", "code_bank300.jsonl", "code_textbook.jsonl"):
        code += load(TECH / f)
    add(code, "code", CAPS["tech_code"])
    add(load(TECH / "cot_zh.jsonl"), "cot", CAPS["tech_cot"])
    tool = []
    for f in ("tool_args.jsonl", "tool_multistep.jsonl", "tool_no_call.jsonl",
              "tool_readout.jsonl", "tool_seq.jsonl", "tool_state.jsonl",
              "tool.jsonl", "tool_refuse.jsonl"):
        tool += load(TECH / f)
    add(tool, "tool", CAPS["tech_tool"])

    print("== 自造补缺（中医/信号）==")
    add(load(GAP), "gap", None)

    print("== LeetCode 题解（真代码）==")
    add(load(LEET), "leetcode", None)

    print("== HTML/JS 真实代码续写 ==")
    add(load(HTMLCODE), "html_code", None)

    print("== 大模型笔记问答 ==")
    add(load(LLMNOTES), "llm_notes", None)

    toks = sum(len(str(r["prompt"])) + len(str(r["answer"])) for r in out) / 1.6
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    base_n = stat.get("base_v813", 1)
    print(f"\n合计 {len(out):,} 条（底座 {base_n:,}，新增 {len(out)-base_n:,} = {(len(out)-base_n)/len(out):.0%}）")
    print(f"估算 {toks/1e6:.0f}M token · 打包 1 遍 = {int(toks/8192):,} 步")
    print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
