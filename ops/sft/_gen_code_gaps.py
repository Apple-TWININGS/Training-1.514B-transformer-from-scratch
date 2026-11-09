#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""补代码能力缺口：只补盘点出来偏少的方向（不做"全能代码助手"的幻想）。

盘点（2026-11-08，pair_v9_clean5）：
  任务：写函数 13,813 ✅ / 测试 3,317 ✅ / 修 bug 2,103 ✅ / SQL 1,969 ✅
       **解释代码 126 / 重构 183 / 算法复杂度 189** ← 缺口
  语言：**Python 13,960（87%）**，JS/TS 56 · Go 32 · Java 23 · C/C++ 25 · Rust 0

因此只出四类：
  code_ml       用指定非 Python 语言实现一个小功能
  code_explain  给一段代码，说清它做什么、关键点、边界
  code_refactor 给一段能跑但有毛病的代码，指出问题并重构
  code_algo     算法思路 + 时间/空间复杂度

用法：
  python ops/sft/_gen_code_gaps.py --n 24 --pilot
  python ops/sft/_gen_code_gaps.py --n 2000
"""
import argparse
import collections
import json
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _build_internal_qa2 import get_key, call   # noqa: E402

OUT = pathlib.Path("D:/_work/sft_out/sft_code_gaps.jsonl")
LANGS = ["JavaScript", "TypeScript", "Java", "C++", "Go", "Rust", "SQL", "Shell"]

EXAMPLES = {
    "code_ml": """示例（Go）：
问：用 Go 写一个函数，判断字符串里的括号是否配对。
答：func isBalanced(s string) bool {
    stack := []rune{}
    pairs := map[rune]rune{')': '(', ']': '[', '}': '{'}
    for _, c := range s {
        switch c {
        case '(', '[', '{':
            stack = append(stack, c)
        case ')', ']', '}':
            if len(stack) == 0 || stack[len(stack)-1] != pairs[c] {
                return false
            }
            stack = stack[:len(stack)-1]
        }
    }
    return len(stack) == 0
}""",
    "code_explain": """示例：
问：解释这段代码的关键点：\nfor i := range items { if i < len(items)-1 { swap(items[i], items[i+1]) } }
答：这段代码在用单层循环做一次冒泡扫描：每轮把当前元素和下一个元素比较并交换，因此最大的元素会被推到末尾。关键点有三：一是只用一次外层遍历，所以它只完成"一趟"冒泡，不是完整排序；二是循环上界是 len(items)-1，避免越界访问 items[i+1]；三是这段代码依赖 swap 是原地交换，否则 items 不会被修改。边界情况：items 为空或只有一个元素时循环体不执行，行为安全。""",
    "code_refactor": """示例：
问：这段代码有问题，请指出并重构：\ndef get_user(id):\n    data = request.get("http://api/users/" + id)\n    return data["name"]
答：问题有三：一是字符串拼接构造 URL，id 里含特殊字符会导致路径注入；二是没有处理网络异常和 404，data 可能不是 JSON 或为空；三是 data["name"] 在字段缺失时抛 KeyError。重构：用 urljoin 并对 id 做 URL 编码；用 try/except 捕获请求异常并区分 4xx/5xx；返回前用 data.get("name") 兜底并显式返回 None 或抛业务异常。""",
    "code_algo": """示例：
问：给定一个整数数组，找出和为给定值的两个数的下标，说说思路和复杂度。
答：用一个哈希表存"值 → 下标"，边遍历边查 target - nums[i] 是否已出现。遍历一次即可，时间 O(n)，空间 O(n)。比双重循环的 O(n²) 快，代价是需要额外哈希表。注意两个边界：同一元素不能重复使用（查到即返回，因为查的是之前出现过的下标），以及存在多组解时返回第一组。""",
}


def valid(kind, q, a):
    if len(q) < 20 or len(a) < 150:
        return False
    if kind == "code_ml":
        return bool(re.search(r"```|def |func |public |SELECT|function|fn |#include", a))
    if kind == "code_explain":
        return bool(re.search(r"关键|因为|所以|复杂度|边界", a)) and "问：" not in a
    if kind == "code_refactor":
        return bool(re.search(r"问题|风险|重构|改成", a))
    if kind == "code_algo":
        return bool(re.search(r"O\(|复杂度", a))
    return False


def build(kind, rng):
    extra = ""
    if kind == "code_ml":
        extra = "本次要求使用的语言：**%s**（不要用 Python）" % rng.choice(LANGS)
    return (f"为「代码助手」造一条训练样本。类型：{kind}。{extra}\n\n"
            f"参考写法：\n{EXAMPLES[kind]}\n\n"
            "要求：只输出**一条新样本**，严格两行「问：」「答：」，不要解释、不要 Markdown 围栏之外的废话。"
            "不要照抄示例的题目。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="从已有输出续跑（不覆盖）；原版进程曾静默死掉丢了 822 条")
    a = ap.parse_args()
    key = get_key()
    rng = random.Random(20261110)

    shares = {"code_ml": 0.50, "code_explain": 0.20,
              "code_refactor": 0.15, "code_algo": 0.15}
    plan = []
    for k, s in shares.items():
        plan += [k] * int(a.n * s)
    plan = plan[:a.n]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows, bad = [], 0
    seen = set()            #: 生成期去重：同一答案不再收了（试产时发现会重复生成同一题）
    seen_q = set()
    #: ── 断点续跑（2026-11-08 加）──
    #: 原版进程在 07:03 静默死掉，822 条产出没有续跑能力，重启就会覆盖。
    #: 这里先把已有的读回来，种进去重集合，并且按已有数量把 plan 补齐而不是重跑。
    if a.resume and OUT.is_file():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(r)
            seen.add(re.sub(r"\s+", "", r["answer"])[:200])
            seen_q.add(re.sub(r"\s+", "", r["prompt"])[:80])
        print("续跑：已有 %d 条，去重集合已载入" % len(rows), flush=True)
        have = collections.Counter(x["tag"] for x in rows)
        plan = []
        for k, s in shares.items():
            plan += [k] * max(0, int(a.n * s) - have.get(k, 0))
        print("还需生成：%s" % dict(collections.Counter(plan)), flush=True)
    for i, kind in enumerate(plan):
        ok = False
        for _ in range(4):
            txt = call(key, build(kind, rng))
            if "答：" not in txt:
                continue
            q, _, ans = txt.partition("答：")
            q = q.replace("问：", "").strip()
            ans = ans.strip()
            qn = re.sub(r"\s+", "", q)[:80]
            an = re.sub(r"\s+", "", ans)[:200]
            if qn in seen_q or an in seen:
                continue          #: 换一条重试
            if valid(kind, q, ans):
                seen_q.add(qn)
                seen.add(an)
                rows.append({"prompt": f"问：{q}\n答：", "answer": ans, "tag": kind})
                ok = True
                break
        if not ok:
            bad += 1
        if (i + 1) % 50 == 0:
            print("  %d/%d · 产出 %d · 不合格 %d" % (i + 1, len(plan), len(rows), bad),
                  flush=True)
            OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                           encoding="utf-8")
        if a.pilot and len(rows) >= 16:
            break

    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    print("\n产出 %d · 不合格 %d · %s" % (len(rows), bad, OUT))
    for r in rows[:6]:
        print("-" * 66)
        print("  [%s] %s" % (r["tag"], r["prompt"].replace("\n", " ")[:110]))
        print("   →", r["answer"].replace("\n", " ")[:160])


if __name__ == "__main__":
    raise SystemExit(main())
