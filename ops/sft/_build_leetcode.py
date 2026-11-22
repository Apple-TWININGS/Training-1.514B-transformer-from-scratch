# -*- coding: utf-8 -*-
"""把 C:\\my_projects\\HTML\\Leetcode 下的两份题解 md 转成 SFT 代码样本。

md 结构（实测）：
    ## 1. #1 两数之和
    **题目**：……
    **Python**
    ```python … ```
    **C++**
    ```cpp … ```
    **思路**：……

每条题出 3 问：写 Python / 写 C++ / 讲思路与复杂度。
两份 md 重叠的题按「题号+题名」去重。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

SRC = [
    pathlib.Path(r"C:\my_projects\HTML\Leetcode\Leetcode100题C++ Python双解法.md"),
    pathlib.Path(r"C:\my_projects\HTML\Leetcode\LeetCode 100 C++ 题解.md"),
]
OUT = pathlib.Path(r"docs\sft\leetcode-20261122.jsonl")

BLOCK = re.compile(r"^##\s+\d+\.\s*#(\d+)\s*(.+?)\s*$", re.M)
CODE = re.compile(r"```(python|cpp|c\+\+|java)\s*\n(.*?)```", re.S)
WANT = re.compile(r"\*\*题目\*\*[：:]\s*(.+?)(?=\n\*\*|\n```|\Z)", re.S)
IDEA = re.compile(r"\*\*思路\*\*[：:]\s*(.+?)(?=\n---|\n##\s|\Z)", re.S)


def parse(path: pathlib.Path) -> list[dict]:
    if not path.is_file():
        print("缺", path)
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    marks = list(BLOCK.finditer(text))
    out = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end():end]
        no, title = m.group(1), m.group(2).strip()
        want = (WANT.search(body) or [None, ""])[1].strip()
        idea = (IDEA.search(body) or [None, ""])[1].strip()
        codes = {lang.lower(): code.strip() for lang, code in CODE.findall(body)}
        py = codes.get("python") or codes.get("py")
        cpp = codes.get("cpp") or codes.get("c++")
        if not (py or cpp):
            continue
        out.append({"no": no, "title": title, "want": want, "idea": idea,
                    "py": py, "cpp": cpp, "src": path.name})
    return out


def main() -> None:
    seen = set()
    probs = []
    for p in SRC:
        for it in parse(p):
            key = it["no"]
            if key in seen:
                continue
            seen.add(key)
            probs.append(it)
    print(f"解析到 {len(probs)} 道题（去重后）")

    rows = []
    for it in probs:
        no, title = it["no"], it["title"]
        desc = it["want"] or title
        base = f"LeetCode #{no} {title}"
        if it["py"]:
            rows.append({"prompt": f"问：用 Python 实现 {base}。题目：{desc}\n答：",
                         "answer": f"```python\n{it['py']}\n```\n\n"
                                   + (f"思路：{it['idea']}" if it["idea"] else ""),
                         "tag": "code_leetcode"})
        if it["cpp"]:
            rows.append({"prompt": f"问：用 C++ 实现 {base}。题目：{desc}\n答：",
                         "answer": f"```cpp\n{it['cpp']}\n```\n\n"
                                   + (f"思路：{it['idea']}" if it["idea"] else ""),
                         "tag": "code_leetcode"})
        if it["idea"]:
            rows.append({"prompt": f"问：讲一下 {base} 的解法思路和时间复杂度。\n答：",
                         "answer": f"{it['idea']}",
                         "tag": "code_leetcode_idea"})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    import collections
    print(f"{len(rows)} 条 → {OUT}（{OUT.stat().st_size/1024:.0f} KB）")
    print("  ", dict(collections.Counter(r["tag"] for r in rows)))
    for r in rows[:2]:
        print("  Q:", r["prompt"].splitlines()[0][:70])
        print("  A:", r["answer"].splitlines()[:2])


if __name__ == "__main__":
    main()
