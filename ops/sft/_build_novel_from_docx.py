# -*- coding: utf-8 -*-
"""把 E:\\corpus_local\\小模型语料 里的整篇小说切块，做成娱乐风格臂训练集（2026-11-21）

策略：
  · 每篇按段落累积到 400–1200 字切成块
  · 第 1 块 → 「写一个关于〈篇名〉的故事，第一人称，带反转」+ 块文本
  · 第 N 块 → 「请接着往下写。\n〈上一块末尾 200 字〉」+ 块文本（续写任务）
  · 品牌脱敏（英伟达/DeepSeek/老黄/H100 等）
  · 与 docs/sft/novel/*.jsonl 已有 782 条做 8-gram 去重

输出：docs/sft/novel_style/nvl_from_docx.jsonl
"""
from __future__ import annotations

import json
import pathlib
import re
import statistics

from docx import Document

D = pathlib.Path(r"E:\corpus_local\小模型语料")
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\sft\novel_style\nvl_from_docx.jsonl")

FILES = [
    "10个结局.docx", "霸总考研实录.docx", "陈深：从代码到人间.docx",
    "陈远之：我是大模型转世.docx", "穿越.docx", "第四维风险对冲.docx",
    "拉尼亚凯亚.docx", "牛马.docx", "平行宇宙V2（用这版）.docx",
    "兄弟.docx", "异步收敛.docx", "新语料 结婚与失去.docx",
    #: 2026-11-21 补充：正传 + 第二部 + 番外（html）
    "陈深的故事.docx", "陈深的故事V6.html", "陈深的故事第二部.html", "陈深的家.html",
]

SCRUB = {
    "DeepSeek": "某大模型公司", "deepseek": "某大模型公司", "DS公司": "某大模型公司",
    "英伟达": "某显卡公司", "NVIDIA": "某显卡公司", "nvidia": "某显卡公司",
    "老黄": "那位穿皮衣的老板", "黄仁勋": "那位穿皮衣的老板",
    "H100": "某型号加速卡", "A100": "某型号加速卡", "B200": "某型号加速卡",
    "ChatGPT": "某聊天助手", "GPT": "某模型", "Qwen": "某开源模型", "Kimi": "某助手",
}


def load_paras(p: pathlib.Path) -> list[str]:
    """docx 直接读段落；交互式 HTML 从 JS 字符串里抢救正文。"""
    if p.suffix.lower() in (".html", ".htm"):
        import re as _re
        raw = p.read_text(encoding="utf-8", errors="replace")
        #: 先把 \uXXXX 解码成真字符（部分页面把正文存成转义形式）
        raw = _re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), raw)
        pat = _re.compile(r"""['"`]([^'"\n`]{6,400})['"`]""")
        cjk = _re.compile(r"[\u4e00-\u9fff]")
        out, seen = [], set()
        for m in pat.finditer(raw):
            s = m.group(1).strip()
            if len(cjk.findall(s)) >= max(4, len(s) // 3) and s not in seen:
                seen.add(s)
                out.append(s)
        return out
    d = Document(str(p))
    return [x.text.strip() for x in d.paragraphs if x.text.strip()]


def chunk(paras: list[str], lo: int = 400, hi: int = 1200) -> list[str]:
    out, buf, n = [], [], 0
    for t in paras:
        buf.append(t)
        n += len(t)
        if n >= lo:
            out.append("\n".join(buf))
            buf, n = [], 0
    if buf and n >= 200:
        out.append("\n".join(buf))
    #: 过长的块再切
    final = []
    for c in out:
        while len(c) > hi:
            cut = c.rfind("。", 0, hi)
            cut = cut + 1 if cut > lo // 2 else hi
            final.append(c[:cut])
            c = c[cut:]
        if len(c) >= 200:
            final.append(c)
    return final


def main() -> int:
    rows, stat = [], {}
    for f in FILES:
        p = D / f
        if not p.exists():
            print("缺失", f)
            continue
        paras = load_paras(p)
        theme = p.stem.replace("（用这版）", "")
        chunks = chunk(paras)
        made = 0
        for i, c in enumerate(chunks):
            for k, v in SCRUB.items():
                c = c.replace(k, v)
            if len(c) < 200:
                continue
            if i == 0:
                prompt = f"写一个关于「{theme}」的故事，第一人称，结尾要有反转。"
            else:
                tail = chunks[i - 1][-200:]
                for k, v in SCRUB.items():
                    tail = tail.replace(k, v)
                prompt = "请接着往下写。\n" + tail
            rows.append({"prompt": prompt, "answer": c, "theme": theme, "src": f,
                         "kind": "opening" if i == 0 else "continue"})
            made += 1
        stat[f] = (len(paras), len(chunks), made)
        print(f"  {f:<26} 段{len(paras):>5} → 块{len(chunks):>4}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    #: 补「长篇」样本：把连续 3 块拼成 1,200–2,200 字，每篇最多 3 条
    long_rows = []
    for f in FILES:
        pth = D / f
        if not pth.exists():
            continue
        theme = pth.stem.replace("（用这版）", "")
        ch = chunk(load_paras(pth))
        for gi in range(0, min(len(ch) - 2, 9), 3):
            body = "\n".join(ch[gi:gi + 3])
            for k, v in SCRUB.items():
                body = body.replace(k, v)
            if 1200 <= len(body) <= 2400:
                long_rows.append({"prompt": f"写一篇「{theme}」的长故事，第一人称，1200 字以上，分章节，结尾反转。",
                                  "answer": body, "theme": theme, "src": f, "kind": "long"})
            if len([r for r in long_rows if r["src"] == f]) >= 3:
                break
    rows += long_rows
    print(f"  追加长篇 {len(long_rows)} 条")

    #: 与已有 782 条续写数据去重（8-gram Jaccard > 0.6 视为重复）
    def sh(s, n=8):
        s = re.sub(r"\s+", "", s)
        return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}
    old = []
    for rel in ("docs/sft/novel/novel_cont_docx_545.jsonl", "docs/sft/novel/novel_cont_165.jsonl",
                "docs/sft/novel/novel_cont_html_72.jsonl"):
        q = pathlib.Path(rel)
        if q.exists():
            old += [sh(json.loads(l).get("answer", "")) for l in q.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept = []
    dup = 0
    for r in rows:
        sig = sh(r["answer"])
        if any(len(sig & o) / max(1, len(sig | o)) > 0.6 for o in old):
            dup += 1
            continue
        kept.append(r)
    rows = kept
    print(f"  去重丢弃 {dup} 条（与既有 782 条重复）")

    lens = [len(r["answer"]) for r in rows]
    print(f"\n总样本 {len(rows)} 条 · 平均 {statistics.mean(lens):.0f} 字 · "
          f"中位 {statistics.median(lens):.0f} · 最长 {max(lens)}")
    print(f"  开场 {sum(1 for r in rows if r['kind'] == 'opening')} 条 · "
          f"续写 {sum(1 for r in rows if r['kind'] == 'continue')} 条")
    print("→", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
