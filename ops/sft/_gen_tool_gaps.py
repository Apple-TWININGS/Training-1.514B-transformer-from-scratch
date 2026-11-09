#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""补工具调用能力：只补能力维度上的空缺（不做公司专属场景）。

盘点结论（2026-11-08）：
  单次调用 1,327 ✅ · 多工具选择 655 ✅
  多步串联 125 ⚠️ · 最终收尾 68 ⚠️
  **失败恢复 0 · 并行调用 0 · 参数澄清 0** ← 这三个是空白

因此本生成器只出四类：
  tool_fail     工具调用失败/报错 → 换工具或重试或如实报告
  tool_parallel 两个互不依赖的任务 → 一次输出多个调用
  tool_clarify  关键参数缺失 → 先追问，不要瞎猜
  tool_chain    3 步以上依赖链 → 每步只做一步，最后收尾

输出格式与现有语料保持一致：
  单调用  {"tool": "...", "args": {...}}
  多调用  {"tool_calls": [{"tool": "...", "args": {...}}, ...]}
  追问/收尾  自然语言

用法：
  python ops/sft/_gen_tool_gaps.py --n 12 --pilot
  python ops/sft/_gen_tool_gaps.py --n 600
"""
import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _build_internal_qa2 import get_key, call   # noqa: E402

OUT = pathlib.Path("D:/_work/sft_out/sft_tool_gaps.jsonl")

#: 复用现有 626 个工具名里的高频项，保持分布一致
TOOLS = ["get_weather(city)", "send_email(to, subject)", "convert_currency(amount, from, to)",
         "search_web(query)", "calendar_add(title, time)", "price_watch(item)",
         "lookup_ce(word)", "timer_set(min)", "kg_to_lb(kg)", "doc_search(kw)",
         "hotel_book(city, date)", "flight_search(from, to, date)", "translate(text, to)",
         "stock_quote(code)", "unit_convert(value, from, to)", "file_read(path)",
         "file_write(path, content)", "map_route(from, to)", "code_run(code)",
         "contact_find(name)", "room_book(room, slot)", "invite(who)",
         "music_play(song)", "speech_to_text(audio)", "image_gen(prompt)"]

KINDS = {
    "tool_fail": ("工具调用失败/报错", 0.25),
    "tool_parallel": ("两个互不依赖的任务", 0.20),
    "tool_clarify": ("关键参数缺失需追问", 0.20),
    "tool_chain": ("3 步以上依赖链", 0.35),
}

SPEC = {
    "tool_fail": """场景要求：
- 给一个用户请求 + 2-4 个可用工具 + **一条失败记录**（如 查无结果 / 超时 / 参数无效 / 权限不足）
- 正确答案必须体现「失败后怎么办」：换等价工具、改参数重试、或如实告知做不到（不许编造结果）
- 若重试/换工具：输出 {"tool": "...", "args": {...}}
- 若确实做不到：用自然语言说明原因并给出替代建议，不要输出 tool JSON""",
    "tool_parallel": """场景要求：
- 给两个**互不依赖**的用户请求（同一句话里提出），可用工具列表里各有一个合适工具
- 正确答案必须是**一次输出两个调用**：
  {"tool_calls": [{"tool": "A", "args": {...}}, {"tool": "B", "args": {...}}]}
- 不要分两步、不要只调一个""",
    "tool_clarify": """场景要求：
- 用户请求里**缺少调用工具所必需的参数**（例如要订酒店但没说城市或日期、要换汇但没说币种）
- 正确答案必须是**追问**：自然语言问清缺的参数，**不要**输出 tool JSON、不要自己假设参数""",
    "tool_chain": """场景要求：
- 给一个需要 3 步以上、后一步依赖前一步结果的请求
- prompt 里给「已完成：」的步骤链，问「下一步？」
- 正确答案只输出**下一步这一次调用**：{"tool": "...", "args": {...}}
- 若已完成所有步骤，改为自然语言收尾总结（不再输出 tool JSON）""",
}


def build_prompt(kind: str, rng: random.Random) -> str:
    ts = rng.sample(TOOLS, rng.randint(2, 4))
    tl = "；".join(ts)
    tail = ("\n\n输出要求：只输出一行 JSON（或一句话），不要解释、不要 Markdown。")
    return (f"你在为一个「会用工具的助手」造一条训练样本。\n\n"
            f"类型：{kind}（{KINDS[kind][0]}）\n"
            f"可用工具：{tl}\n\n"
            f"{SPEC[kind]}\n\n"
            f"请输出**一条**样本，严格两行格式：\n"
            f"问：<用户请求（可含已完成步骤）>\n"
            f"答：<助手输出>" + tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    key = get_key()
    rng = random.Random(20261108)

    plan = []
    for kind, (_, share) in KINDS.items():
        plan += [kind] * max(1, int(a.n * share))
    plan = plan[:a.n]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows, skip = [], 0
    for i, kind in enumerate(plan):
        txt = call(key, build_prompt(kind, rng))
        if "答：" not in txt:
            skip += 1
            continue
        q, _, ans = txt.partition("答：")
        q = q.replace("问：", "").strip()
        ans = ans.strip().splitlines()[0] if ans.strip() else ""
        if len(q) < 8 or len(ans) < 8:
            skip += 1
            continue
        rows.append({"prompt": f"问：{q}\n答：", "answer": ans, "tag": kind})
        if (i + 1) % 25 == 0:
            print("  %d/%d · 产出 %d · 跳过 %d" % (i + 1, len(plan), len(rows), skip), flush=True)
            OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
        if a.pilot and len(rows) >= 12:
            break

    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    print("\n产出 %d 条 · 跳过 %d · 输出 %s" % (len(rows), skip, OUT))
    for r in rows[:6]:
        print("-" * 66)
        print("  [%s] %s" % (r["tag"], r["prompt"].replace("\n", " ")[:110]))
        print("   →", r["answer"][:150])


if __name__ == "__main__":
    raise SystemExit(main())
