# -*- coding: utf-8 -*-
"""把代码 SFT 里的**中文标识符**改成 ASCII，并用判据的净化闸自检。

判据闸（`research/bench_judge._code_hygiene`）的规则：
    剥掉注释（`#` `//` `/* */`）与字符串（`"…"` `'…'` `\"\"\"…\"\"\"`）之后，
    **剩下的代码里不能有任何中文**，括号要配对，`func 名字(` 要合法。

所以：
    - 注释里的中文、字符串里的中文（docstring）**不影响**；
    - 但 `def 找出偶数(list):`、`list_偶数 = ...` 这种**标识符**必须改。

用法：
    python ops/_sanitize_code_sft.py --write      # 产出 code_sft_ascii.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from research.bench_judge import _code_hygiene, _CODE_CJK  # noqa: E402

SRC = R / "docs/doc-index/code_sft_clean.json"
OUT = R / "docs/doc-index/code_sft_ascii.json"

DICT = {"找出偶数": "find_even", "偶数": "even", "列表": "lst", "求和": "sum_all",
        "排序": "sort_list", "反转": "reverse", "阶乘": "factorial", "回文": "is_palindrome",
        "闰年": "is_leap", "交换": "swap", "计数": "count_char", "素数": "is_prime",
        "最大": "maximum", "最小": "minimum", "字符串": "s", "数组": "arr",
        "字典": "d", "链表": "head", "节点": "node", "二叉树": "tree"}
TOKEN = re.compile(r"[A-Za-z_\u4e00-\u9fff][\w\u4e00-\u9fff]*")


def ascii_name(name: str, used: set[str]) -> str:
    for zh, en in DICT.items():
        if zh in name:
            base = en
            break
    else:
        base = "tmp"
    cand, i = base, 1
    while cand in used:
        i += 1
        cand = f"{base}{i}"
    used.add(cand)
    return cand


def sanitize(code: str) -> str:
    """逐行处理：注释与字符串原样保留，**只改代码区的中文标识符**。"""
    used = set(re.findall(r"[A-Za-z_]\w*", code))
    out_lines = []
    in_triple = False
    for line in code.splitlines():
        if in_triple:
            out_lines.append(line)
            if line.count('"""') % 2 or line.count("'''") % 2:
                in_triple = False
            continue
        stripped = line.lstrip()
        if stripped.startswith('"""') or stripped.startswith("'''"):
            q = stripped[:3]
            if line.count(q) % 2:
                in_triple = True
            out_lines.append(line)
            continue
        if stripped.startswith("#"):
            out_lines.append(line)
            continue

        #: 把行切成「代码段 / 字符串段 / 注释段」
        segs, buf, i = [], "", 0
        while i < len(line):
            ch = line[i]
            if ch == "#":
                segs.append(("code", buf))
                segs.append(("rest", line[i:]))
                buf = ""
                break
            if ch in "\"'":
                q, j = ch, i + 1
                while j < len(line):
                    if line[j] == "\\":
                        j += 2
                        continue
                    if line[j] == q:
                        break
                    j += 1
                segs.append(("code", buf))
                segs.append(("str", line[i:j + 1]))
                buf = ""
                i = j + 1
                continue
            buf += ch
            i += 1
        else:
            segs.append(("code", buf))

        fixed = []
        for kind, seg in segs:
            if kind != "code" or not _CODE_CJK.search(seg):
                fixed.append(seg)
                continue

            def repl(m: re.Match) -> str:
                name = m.group(0)
                if not _CODE_CJK.search(name):
                    return name
                return ascii_name(name, used)
            fixed.append(TOKEN.sub(repl, seg))
        out_lines.append("".join(fixed))
    return "\n".join(out_lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    data = json.loads(SRC.read_text(encoding="utf-8"))["sft"]
    keep, fixed, dropped = [], [], []
    for it in data:
        ans = it["answer"]
        if _code_hygiene(ans) is None:
            keep.append({"prompt": it["prompt"], "answer": ans})
            continue
        new = sanitize(ans)
        if _code_hygiene(new) is None:
            fixed.append({"prompt": it["prompt"], "answer": new})
        else:
            dropped.append((_code_hygiene(new), ans))

    out = keep + fixed
    print(f"原本就干净 {len(keep)} · 修好 {len(fixed)} · 修不好丢弃 {len(dropped)} → 共 {len(out)}")
    ok = sum(1 for x in out if _code_hygiene(x["answer"]) is None)
    print(f"自检：{ok}/{len(out)} 通过净化闸")
    if dropped:
        print("丢弃原因分布:", {r: sum(1 for x, _ in dropped if x == r) for r, _ in dropped})
    for x in fixed[:3]:
        print("  修后:", x["answer"].splitlines()[0][:80])
    if a.write:
        OUT.write_text(json.dumps({"sft": out}, ensure_ascii=False), encoding="utf-8")
        print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
