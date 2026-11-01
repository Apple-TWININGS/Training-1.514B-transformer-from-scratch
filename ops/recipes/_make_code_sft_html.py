# -*- coding: utf-8 -*-
"""从 `D:\\my_projects\\HTML` 的题解里造 **代码 SFT 数据**（题目 → 直接给代码）。

为什么这条最值：我们 code 期中 **0/25**，而这里有两份"LeetCode 100 题 C++ + Python 双解"
（102 KB + 57 KB）+ ACM 200 题（44 KB）+ 一份 docx（144 KB）。
这类"题面 → 完整函数"的形态，正是我们代码语料里最缺的。

⚠️ 排除第三方库：`太阳系与银河系/lib/three/*.js` 有 1.7 MB，那是打包压缩过的 three.js，
喂进去只会教模型写 minified 垃圾 —— 必须在扫描阶段就排除。

产物：`docs/doc-index/code_sft_html.json`（`{"sft":[...]}`，可直接喂 `posttrain sft`）

用法：python ops/recipes/_make_code_sft_html.py
"""
from __future__ import annotations

import json
import pathlib
import re

SRC = pathlib.Path(r"D:\my_projects\HTML")
OUT = pathlib.Path("docs/doc-index/code_sft_html.json")
EXCLUDE = ("lib\\", "lib/", "three.module", "three.min", "vendor", "node_modules")
LANG_ALIAS = {"cpp": "C++", "c++": "C++", "python": "Python", "py": "Python",
              "java": "Java", "go": "Go", "javascript": "JavaScript", "js": "JavaScript"}
PROMPT = "用 {lang} 实现下面的题目，只给代码，不要解释：\n{q}"


def md_text(p: pathlib.Path) -> str:
    if p.suffix.lower() == ".pdf":
        try:
            import pymupdf
            with pymupdf.open(p) as d:
                return "\n".join(pg.get_text("text") for pg in d)
        except Exception:                          # noqa: BLE001
            return ""
    if p.suffix.lower() == ".docx":
        import zipfile
        try:
            with zipfile.ZipFile(p) as z:
                xml = z.read("word/document.xml").decode("utf-8", "replace")
            xml = re.sub(r"</w:p>", "\n", xml)
            return re.sub(r"<[^>]+>", "", xml)
        except Exception:                          # noqa: BLE001
            return ""
    return p.read_text(encoding="utf-8", errors="ignore")


def main() -> int:
    rows = []
    for p in sorted(SRC.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".md", ".pdf", ".docx"):
            continue
        rel = str(p.relative_to(SRC))
        if any(x in rel for x in EXCLUDE):
            continue
        if not any(k in rel for k in ("Leetcode", "LeetCode", "ACM", "leetcode")):
            continue
        text = md_text(p)
        if len(text) < 500:
            continue
        #: 按标题切段，每段找第一个代码块
        chunks = re.split(r"(?m)^(#{1,4}\s*.+)$", text)
        for i in range(1, len(chunks) - 1, 2):
            title = chunks[i].lstrip("# ").strip()
            body = chunks[i + 1]
            m = re.search(r"```(\w+)?\n(.*?)```", body, re.S)
            if not m:
                continue
            lang_raw = (m.group(1) or "").lower()
            lang = LANG_ALIAS.get(lang_raw)
            if not lang:
                continue
            code = m.group(2).strip("\n")
            if len(code) < 40:
                continue
            desc = re.sub(r"```.*?```", " ", body[: body.find(m.group(0))], flags=re.S)
            desc = re.sub(r"\s+", " ", desc).strip()[:300]
            q = f"{title}。{desc}" if desc else title
            rows.append({"prompt": PROMPT.format(lang=lang, q=q), "answer": code,
                         "src": rel, "lang": lang})

    #: 去重（同一题面 + 同一代码）
    seen, uniq = set(), []
    for r in rows:
        k = (r["prompt"][:200], r["answer"][:200])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"sft": [{"prompt": r["prompt"], "answer": r["answer"]} for r in uniq]},
                              ensure_ascii=False), encoding="utf-8")
    import collections
    c = collections.Counter(r["lang"] for r in uniq)
    print(f"{len(uniq)} 条代码 SFT（去重前 {len(rows)}）→ {OUT}")
    print("语言分布：", dict(c))
    for r in uniq[:3]:
        print("\n--- 样例 ---")
        print("Q:", r["prompt"][:160].replace("\n", " "))
        print("A:", r["answer"][:160].replace("\n", " ⏎ "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
