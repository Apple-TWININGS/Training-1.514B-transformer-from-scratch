# -*- coding: utf-8 -*-
"""补齐两个薄桶：菜谱 2,000 行 + 小说续写 3,000 行（2026-11-16）

来源（全在 E:\\corpus_local\\小模型语料）：
  菜谱：03_200种中西式菜肴烹饪方法.txt（200 道，菜名｜步骤）
        02_红烧肉_烤鸭_老北京小吃.txt / 01_毛肚_海底捞_烧烤.txt / gen/food_170.txt（常识句）
  小说：陈深的故事V6.html / 第二部.html / 陈深的家.html（HTML 正文）
        穿越 / 兄弟 / 牛马 / 平行宇宙V2 / 第四维风险对冲 / 拉尼亚凯亚 / 异步收敛 /
        10个结局 / 陈深的故事 / 陈深：从代码到人间 / 陈远之 / 霸总考研实录（docx）

输出（与 api_gen 同格式）：
  E:\\corpus_local\\小模型语料\\out\\sft_recipe_supp.jsonl
  E:\\corpus_local\\小模型语料\\out\\sft_novel_supp.jsonl
"""
from __future__ import annotations

import html
import json
import pathlib
import re

ROOT = pathlib.Path(r"E:\corpus_local\小模型语料")
OUT = ROOT / "out"

#: 小说文件（不含 199 管综/清华笔记那类非小说）
NOVELS = [
    #: 2026-11-16：三个 html 抽出来是标题/导航（"陈深的故事 V6 · 鲸鱼昼夜 · 万卡集群"），
    #: 题面全是同一段样板，质量不合格 → 只保留 docx
    "穿越.docx", "兄弟.docx", "牛马.docx", "平行宇宙V2（用这版）.docx",
    "第四维风险对冲.docx", "拉尼亚凯亚.docx", "异步收敛.docx", "10个结局.docx",
    "陈深的故事.docx", "陈深：从代码到人间.docx", "陈远之：我是大模型转世.docx",
    "霸总考研实录.docx",
]


def read_docx(p: pathlib.Path) -> str:
    from docx import Document  # noqa: PLC0415

    doc = Document(str(p))
    parts = [para.text for para in doc.paragraphs if para.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" ".join(c.text.strip() for c in row.cells if c.text.strip()))
    return "\n".join(parts)


def read_html(p: pathlib.Path) -> str:
    raw = p.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", "\n", raw)
    return html.unescape(raw)


def clean(text: str) -> str:
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


#: ── 一、菜谱 ────────────────────────────────────────────────
DISH_Q = [
    "问：{name}怎么做？\n答：",
    "问：{name}的做法是什么？\n答：",
    "问：请教我{name}的做法。\n答：",
    "问：{name}的步骤？\n答：",
    "问：想学{name}，需要哪些步骤？\n答：",
    "问：{name}怎么做好吃？\n答：",
    "问：用一句话说清{name}的做法。\n答：",
    "问：{name}的家常做法？\n答：",
]


def build_recipe() -> list[dict]:
    rows: list[dict] = []

    #: ① 200 道菜：菜名｜步骤
    p = ROOT / "03_200种中西式菜肴烹饪方法.txt"
    dishes = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        m = re.match(r"^(\d{2,4})\s*(.{1,20}?)[｜|]\s*(.+)$", line)
        if m:
            dishes.append((m.group(2).strip(), m.group(3).strip()))
    print(f"  菜谱：解析到 {len(dishes)} 道菜")
    for name, steps in dishes:
        #: 8 种问法轮转，每个菜名配 8 条（prompt 不同、答案相同）
        for q in DISH_Q:
            rows.append({"prompt": q.format(name=name), "answer": steps, "tag": "recipe"})

    #: ② 常识句 → 问答（把陈述句转成"为什么/有什么讲究"）
    facts = []
    for fn in ("02_红烧肉_烤鸭_老北京小吃.txt", "01_毛肚_海底捞_烧烤.txt", "gen/food_170.txt"):
        fp = ROOT / fn
        if not fp.is_file():
            continue
        for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            #: 2026-11-16：这批 txt 里混着「问：…答：…」格式的行，直接当常识句会造出
            #: 「问：关于问：你会…」这种畸形题面（第一版就是），这里先剔掉
            if line.startswith("问：") or "答：" in line or "？" in line[-3:]:
                continue
            if 12 <= len(line) <= 120 and not line.startswith("#"):
                facts.append(line)
    print(f"  菜谱：常识句 {len(facts)} 条")
    for f in facts:
        subj = f.split("是")[0][:12] if "是" in f[:20] else f[:10]
        rows.append({"prompt": f"问：{subj}有什么讲究？\n答：", "answer": f, "tag": "recipe"})
        rows.append({"prompt": f"问：关于{subj}，说一个关键点。\n答：", "answer": f, "tag": "recipe"})

    return rows


#: ── 二、小说续写 ────────────────────────────────────────────
PROMPT = "请接着往下写。\n"


def build_novel(target: int = 3000) -> list[dict]:
    chunks = []
    for name in NOVELS:
        p = ROOT / name
        if not p.is_file():
            print(f"  [跳过] {name}（不存在）")
            continue
        try:
            text = read_html(p) if p.suffix == ".html" else read_docx(p)
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {name}：{type(exc).__name__}")
            continue
        text = clean(text)
        chunks.append((name, text))
        print(f"  {name}: {len(text):,} 字符")

    rows: list[dict] = []
    #: 2026-11-16：docx 的正文常常是**一整段**，按段落切只能出几十条 ——
    #: 改成滑窗：题面 400 字，答案取接下来的 250 字，步长 300。
    HEAD, TAIL, STRIDE = 400, 250, 300
    for name, text in chunks:
        flat = "".join(text.split("\n"))
        if len(flat) < HEAD + TAIL:
            continue
        for i in range(0, len(flat) - HEAD - TAIL, STRIDE):
            head = flat[i:i + HEAD]
            tail = flat[i + HEAD:i + HEAD + TAIL]
            if len(head) < HEAD or len(tail) < TAIL:
                break
            rows.append({"prompt": PROMPT + head, "answer": tail, "tag": "novel"})
    print(f"  小说：候选 {len(rows)} 条")
    #: 去重（题面前 80 字）
    seen, uniq = set(), []
    for r in rows:
        k = r["prompt"][:80]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    return uniq[:target]




def build_novel_from_corpus(target: int) -> list[dict]:
    """从 corpus-v21/novel/*.bin 解码正文，做续写对（在训练机上跑）。"""
    import numpy as np  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    d = pathlib.Path("/root/autodl-tmp/corpus-v21/novel")
    bins = sorted(x for x in d.glob("*.bin") if x.stat().st_size > 1 << 20)
    rows: list[dict] = []
    for b in bins:
        arr = np.fromfile(b, dtype=np.uint16, count=3_000_000)
        text = tok.decode([int(x) for x in arr])
        flat = "".join(text.split("\n"))
        for i in range(0, max(0, len(flat) - 650), 600):
            head = flat[i:i + 400]
            tail = flat[i + 400:i + 650]
            if len(head) < 400 or len(tail) < 250:
                break
            rows.append({"prompt": PROMPT + head, "answer": tail, "tag": "novel"})
            if len(rows) >= target:
                return rows
    return rows

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rec = build_recipe()
    nov = build_novel()

    for name, rows in (("sft_recipe_supp.jsonl", rec), ("sft_novel_supp.jsonl", nov)):
        p = OUT / name
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"✅ {name}: {len(rows):,} 行 · {p.stat().st_size/1e6:.1f} MB")

    print("\n样例：")
    for rows, label in ((rec, "菜谱"), (nov, "小说")):
        if rows:
            r = rows[0]
            print(f"  [{label}] {r['prompt'][:60]!r} → {r['answer'][:80]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
