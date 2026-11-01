# -*- coding: utf-8 -*-
"""教师生成的 Go 代码：**质量闸**（用户要求"写完你检查质量"）。

四道闸，每道都对应一类真实翻车：
    ① **语法**：tree-sitter 解析 Go，有 ERROR 节点直接丢（没有 go 工具链也能真解析）；
    ② **结构**：必须有 `package` 声明 + 至少一个 `func`；少于 12 行视为玩具；
    ③ **标识符**：剥掉注释与字符串后不能有中文（否则和我们评测闸 `_code_hygiene` 打架）；
    ④ **去重**：md5 完全重复 + simhash 汉明 ≤4 近似重复。

另外做一次**内容体检**（不算硬闸，打印出来给我人工看）：
    - 是否 import 了东西却没用到（`fmt`/`errors` 常见）；
    - 是否出现 `TODO`/`省略`/`...` 这种偷懒标记；
    - 是否把并发题写成了串行（题面含 goroutine/channel 但代码里没有 `go ` / `chan `）。

产出：`docs/doc-index/go_teacher_clean.json` + `docs/Go-SFT-质量报告.md`
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re

from tree_sitter_language_pack import get_parser

RAW = pathlib.Path("docs/doc-index/go_teacher_raw.jsonl")
OUT = pathlib.Path("docs/doc-index/go_teacher_clean.json")
REPORT = pathlib.Path("docs/Go-SFT-质量报告.md")
CJK = re.compile(r"[\u4e00-\u9fff]")
PARSER = get_parser("go")


def strip_comments_strings(code: str) -> str:
    s = re.sub(r"`[^`]*`", " ", code)                      #: 反引号原始字符串
    s = re.sub(r'"(?:[^"\\\n]|\\.)*"', " ", s)
    s = re.sub(r"//[^\n]*", " ", s)
    s = re.sub(r"/\*(?:.|\n)*?\*/", " ", s)
    return s


def simhash(text: str, bits: int = 64) -> int:
    toks = re.findall(r"[A-Za-z_]\w*|\d+", text.lower())
    vec = [0] * bits
    for t in toks:
        h = int(hashlib.md5(t.encode()).hexdigest()[:16], 16)
        for i in range(bits):
            vec[i] += 1 if (h >> i) & 1 else -1
    return sum(1 << i for i in range(bits) if vec[i] > 0)


def main() -> int:
    rows = [json.loads(x) for x in RAW.read_text(encoding="utf-8").splitlines() if x.strip()]
    keep, drop, seen, sims, notes = [], collections.Counter(), set(), [], []
    for r in rows:
        code, q = r["code"], r["q"]
        body = strip_comments_strings(code)
        tree = PARSER.parse(code.encode())
        if tree.root_node.has_error:
            drop["语法错（tree-sitter 报 ERROR）"] += 1
            continue
        if "package " not in code or "func " not in code:
            drop["缺 package/func 结构"] += 1
            continue
        if len(code.splitlines()) < 12:
            drop["少于 12 行（玩具）"] += 1
            continue
        if CJK.search(body):
            drop["代码标识符含中文"] += 1
            continue
        h = r.get("h") or hashlib.md5(code.encode()).hexdigest()
        if h in seen:
            drop["完全重复"] += 1
            continue
        sh = simhash(code)
        if any(bin(sh ^ s).count("1") <= 4 for s in sims):
            drop["近似重复(汉明≤4)"] += 1
            continue
        seen.add(h)
        sims.append(sh)

        flags = []
        for imp in ("fmt", "errors", "sync", "context", "time", "http", "json"):
            if re.search(rf'"{imp}"', code) and not re.search(rf"\b{imp}\.", code):
                flags.append(f"import {imp} 未使用")
        if re.search(r"TODO|省略|\.\.\.", code, re.I):
            flags.append("含偷懒标记")
        if any(k in q for k in ("goroutine", "channel", "并发", "select", "errgroup")) \
                and "go " not in code and "chan " not in code:
            flags.append("并发题写成串行")
        if flags:
            notes.append((q, flags))
        keep.append({"prompt": f"用 Go 实现，只给代码，不要解释：\n{q}", "answer": code,
                     "src": "teacher"})

    OUT.write_text(json.dumps({"sft": keep}, ensure_ascii=False), encoding="utf-8")
    lines = ["# 教师生成 Go SFT：质量报告", "",
             f"原始 **{len(rows)}** 条 → 入库 **{len(keep)}** 条（{len(keep)/max(1,len(rows))*100:.1f}%）", "",
             "| 剔除原因 | 条数 |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in drop.most_common()]
    lines += ["", f"## 内容体检（{len(notes)} 条有提醒，未剔除）", ""]
    for q, f in notes[:15]:
        lines.append(f"- `{q[:40]}` → {'；'.join(f)}")
    lines += ["", "## 已知局限", "",
              "- 这是**语法级**验证（tree-sitter），不是编译级：没有 go 工具链，类型错误、未使用变量抓不到；",
              "- 教师生成的分布在 30 个主题内，**只能当 SFT 补充**，不进预训练；",
              "- 每条入库后应占代码 SFT ≤20%，且带 `src=teacher` 以便 ablation。"]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} → 保留 {len(keep)}")
    print("剔除：", dict(drop.most_common()))
    print("体检提醒：", len(notes))
    print(f"→ {OUT} · {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
