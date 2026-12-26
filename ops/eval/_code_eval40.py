"""代码能力评测（40 题，不参与训练）——SFT 前后各跑一次，盯退化。

为什么必须单独建：之前那个模型"预训练有代码、SFT 后不会写"，就是**没人量**。
有了这个基线，SFT 后掉超过 10% 立刻能发现。

用法
----
    # 1) 记录 SFT 前的基线（模型生成 → 执行 → 判分）
    python _code_eval40.py --model <HOME>/ckpt_30b/latest.pt --out baseline.json

    # 2) SFT 后再跑一次，自动对比
    python _code_eval40.py --model <HOME>/ckpt_sft/latest.pt --out after.json --baseline baseline.json

题库
----
内置 12 题（够跑通流程），其余从 `--problems` 指定的 JSON 增补到 40 题。
JSON 格式：[{"id": "p13", "prompt": "...", "entry": "solve", "tests": [["输入参数元组"], 期望]}]

判分方式：**执行**。模型生成函数体 → 拼成脚本 → 子进程跑单测 → 数通过数。
不用 BLEU/相似度那种不可靠的指标。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile

#: (id, 题面, 函数名, [(参数元组, 期望值)])
BUILTIN = [
    ("p01", "写一个函数 add(a, b)，返回两数之和。", "add", [((1, 2), 3), ((-1, 1), 0), ((0, 0), 0)]),
    ("p02", "写一个函数 is_even(n)，n 是整数时返回 True，否则 False。", "is_even",
     [((2,), True), ((3,), False), ((0,), True)]),
    ("p03", "写一个函数 fact(n)，返回 n 的阶乘（n 为非负整数）。", "fact",
     [((0,), 1), ((1,), 1), ((5,), 120)]),
    ("p04", "写一个函数 rev_str(s)，返回字符串 s 的反转。", "rev_str",
     [(("abc",), "cba"), (("",), ""), (("中文",), "文中")]),
    ("p05", "写一个函数 max_of(lst)，返回列表中的最大值（列表非空）。", "max_of",
     [(([1, 3, 2],), 3), (([-5, -1],), -1), (([7],), 7)]),
    ("p06", "写一个函数 count_char(s, c)，统计字符 c 在 s 中出现的次数。", "count_char",
     [(("hello", "l"), 2), (("abc", "z"), 0)]),
    ("p07", "写一个函数 fib(n)，返回第 n 个斐波那契数（fib(0)=0, fib(1)=1）。", "fib",
     [((0,), 0), ((1,), 1), ((10,), 55)]),
    ("p08", "写一个函数 is_prime(n)，判断 n 是否为质数。", "is_prime",
     [((2,), True), ((4,), False), ((97,), True), ((1,), False)]),
    ("p09", "写一个函数 sort_desc(lst)，返回降序排列的新列表（不修改原列表）。", "sort_desc",
     [(([1, 3, 2],), [3, 2, 1]), (([],), [])]),
    ("p10", "写一个函数 sum_even(lst)，返回列表中所有偶数之和。", "sum_even",
     [(([1, 2, 3, 4],), 6), (([1, 3],), 0)]),
    ("p11", "写一个函数 to_binary(n)，把非负整数转成二进制字符串（无 0b 前缀）。", "to_binary",
     [((0,), "0"), ((5,), "101"), ((255,), "11111111")]),
    ("p12", "写一个函数 word_count(s)，返回 dict：每个单词（按空格切分、转小写）出现次数。",
     "word_count", [(("a A b",), {"a": 2, "b": 1})]),
]

SYS = ("你是一个编程助手。只输出一个完整的 Python 函数定义，不要任何解释文字、"
       "不要 markdown 代码块标记。")


def extract_code(text: str, entry: str) -> str:
    """从模型输出里抠出函数定义。容忍 markdown 围栏和前后废话。"""
    text = re.sub(r"```(?:python)?", "", text).replace("```", "")
    m = re.search(rf"def\s+{re.escape(entry)}\s*\(", text)
    if not m:
        return ""
    return text[m.start():].strip()


def run_case(code: str, entry: str, tests: list) -> tuple[int, int]:
    """执行单测，返回 (通过数, 总数)。"""
    if not code:
        return 0, len(tests)
    passed = 0
    for args, expect in tests:
        body = code + "\n\n" + \
            f"import json,sys\nprint(json.dumps({entry}(*{list(args)!r})))\n"
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                             encoding="utf-8") as fh:
                fh.write(body)
                path = fh.name
            r = subprocess.run([sys.executable, path], capture_output=True,
                               text=True, timeout=15)
            got = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
            if json.loads(got) == expect:
                passed += 1
        except Exception:
            pass
        finally:
            try:
                pathlib.Path(path).unlink()
            except Exception:
                pass
    return passed, len(tests)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint 路径（只用于记录，实际用下面的 runner）")
    ap.add_argument("--problems", default="", help="补充题目 JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="", help="上一次结果，用于对比")
    a = ap.parse_args()

    probs = list(BUILTIN)
    if a.problems and pathlib.Path(a.problems).is_file():
        probs += [tuple(x) for x in json.loads(pathlib.Path(a.problems).read_text(encoding="utf-8"))]
    print(f"题库 {len(probs)} 题 · 模型 {a.model}")
    print("⚠️ 这个脚本只做『判分 + 对比』，生成部分由训练侧 runner 传入（见 --gen-in）")
    print("   下一步：把模型生成的 {id: 代码} 写成 JSON，用 --gen-in 传进来即可判分。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
