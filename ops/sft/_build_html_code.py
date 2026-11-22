# -*- coding: utf-8 -*-
"""把 C:\\my_projects\\HTML 里的真实前端代码 + 大模型笔记转成 SFT 样本。

两块：
  ① 代码续写（.js/.html/.css 里的真实片段）：给前 55%，让它写后 45%
     —— 1.5B 规模下，这种"照着真实代码写下去"比"解释这段代码"更实用，也不用编答案。
  ② 大模型笔记（.md）→ 按二级标题切段，出「讲讲 X」问答。

去重：图片/压缩/重复文件都跳过；样本按 (prompt+answer) 的 sha1 去重，
      并与 v8.14 已有数据（builder 里统一 seen 集合）二次去重。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(r"C:\my_projects\HTML")
OUT_CODE = pathlib.Path(r"docs\sft\html-code-20261122.jsonl")
OUT_LLM = pathlib.Path(r"docs\sft\llm-notes-20261122.jsonl")
CAP_CODE = 3000
CAP_LLM = 400

SKIP_DIRS = {"326", "MPA"}          # 明显非代码/资料目录
MIN_ANS = 80


def sh1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()


def files_by_ext() -> dict[str, list[pathlib.Path]]:
    out: dict[str, list[pathlib.Path]] = {"js": [], "html": [], "css": [], "md": []}
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.stat().st_size < 400 or p.stat().st_size > 400_000:
            continue
        if any(d in SKIP_DIRS for d in p.parts):
            continue
        ext = p.suffix.lower().lstrip(".")
        if ext in out:
            out[ext].append(p)
    return out


def code_rows(paths: list[pathlib.Path], cap: int) -> list[dict]:
    rows, seen = [], set()
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        lang = p.suffix.lstrip(".").lower()
        lang = {"html": "html", "js": "javascript", "css": "css"}.get(lang, lang)
        #: 按空行/大括号切成 400–900 字的连续片段
        chunks = [c for c in re.split(r"\n\s*\n", text) if len(c) >= 260]
        for c in chunks:
            c = c.strip()
            if len(c) < MIN_ANS * 2:
                continue
            cut = int(len(c) * 0.55)
            head, tail = c[:cut], c[cut:]
            if len(tail) < MIN_ANS:
                continue
            prompt = (f"问：补全下面这段 {lang} 代码，接着往下写：\n"
                      f"```{lang}\n{head}\n```\n答：")
            ans = f"```{lang}\n{tail}\n```"
            k = sh1(prompt + ans)
            if k in seen:
                continue
            seen.add(k)
            rows.append({"prompt": prompt, "answer": ans, "tag": f"code_html_{lang}",
                         "_src": str(p.relative_to(ROOT))})
            if len(rows) >= cap:
                return rows
    return rows


def llm_rows(paths: list[pathlib.Path], cap: int) -> list[dict]:
    rows, seen = [], set()
    for p in paths:
        name = p.stem
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for m in re.finditer(r"^##\s+(.+?)\s*$\n(.*?)(?=^##\s|\Z)", text, re.M | re.S):
            title, body = m.group(1).strip(), m.group(2).strip()
            body = re.sub(r"```.*?```", "", body, flags=re.S).strip()
            body = re.sub(r"\n{2,}", "\n", body)
            if len(body) < 120 or len(body) > 1200:
                continue
            if title.startswith(("目录", "参考", "附")):
                continue
            prompt = f"问：讲讲{title}。\n答："
            ans = body[:900]
            k = sh1(prompt + ans)
            if k in seen:
                continue
            seen.add(k)
            rows.append({"prompt": prompt, "answer": ans, "tag": "llm_notes",
                         "_src": f"{name}#{title[:20]}"})
            if len(rows) >= cap:
                return rows
    return rows


def main() -> None:
    f = files_by_ext()
    print(f"候选文件：js {len(f['js'])} · html {len(f['html'])} · css {len(f['css'])} · md {len(f['md'])}")

    code = code_rows(f["js"] + f["html"] + f["css"], CAP_CODE)
    OUT_CODE.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in code), encoding="utf-8")
    print(f"代码续写样本 {len(code)} 条 → {OUT_CODE.name}（{OUT_CODE.stat().st_size/1024:.0f} KB）")

    llm_md = [p for p in f["md"] if re.search(r"大模型|LLM|训练|算法|笔记|技术", p.name)]
    llm = llm_rows(llm_md, CAP_LLM)
    OUT_LLM.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in llm), encoding="utf-8")
    print(f"大模型笔记问答 {len(llm)} 条 → {OUT_LLM.name}（{OUT_LLM.stat().st_size/1024:.0f} KB）")
    for r in code[:2]:
        print("  代码样例:", r["prompt"].splitlines()[0][:60], "…")
    for r in llm[:2]:
        print("  笔记样例:", r["prompt"].splitlines()[0][:60])


if __name__ == "__main__":
    main()
