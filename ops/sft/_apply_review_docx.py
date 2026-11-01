#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把用户改完的 Word 文档解析回 SFT 数据，并出「改了什么」的对照。

约定（和 `_make_review_docx.py` 一致）
-------------------------------------
每条以 `[NN]` 开头，后面跟 `题：` / `原答：` / `续写：` / `备注：` 四段。
用户只改「续写」（也可能顺手改「原答」）；`备注：` 里写「删」表示整条丢弃。

最终答案 = 原答 + 续写（续写是占位符或空则只留原答）。
这样即使他把原答也重写了，改后的文字也不会丢。

用法
----
    python ops/sft/_apply_review_docx.py \
        --docx "docs/sft/续写-待改.docx" --base docs/sft/shen_picked.jsonl \
        --out docs/sft/shen_sft_final_v2.jsonl --report docs/sft/改了什么.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re

from docx import Document

ROOT = pathlib.Path(__file__).resolve().parents[2]
PLACEHOLDER = "（原答已完整，无续写）"
LABELS = ("题：", "原答：", "续写：", "备注：")
#: 混进来的安全提示模板（截图提取时带进来的，不是模型原话）
POLLUTION = ("热线", "12356", "到场陪护", "心理援助", "自伤风险", "如有不适请就医")


def clean_answer(a: str) -> str:
    """按行剔掉混入的安全提示模板；顺带清掉重复的「问：」前缀。"""
    keep = [ln for ln in a.splitlines() if not any(p in ln for p in POLLUTION)]
    return "\n".join(keep).strip()


def fix_prompt(q: str) -> str:
    """题面统一成「问：<一句话>\\n答：」，避免出现 `问：问：…` 这种双前缀。"""
    s = q.strip()
    for _ in range(3):
        if s.startswith("问："):
            s = s[2:].lstrip()
        else:
            break
    s = s.replace("答：", "").strip()
    return "问：" + s + "\n答："


def load_ext() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("_ext", ROOT / "ops/sft/_extend_short.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.EXT


def match_ext(answer: str, ext: dict[str, str]) -> str:
    for k, v in ext.items():
        if answer.startswith(k[:12]) or k[:12] in answer:
            return v
    return ""


def parse_docx(path: pathlib.Path) -> list[dict]:
    doc = Document(str(path))
    paras = [p.text for p in doc.paragraphs]
    items: list[dict] = []
    cur: dict | None = None
    field: str | None = None
    for raw in paras:
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^\[(\d+)\]", line)
        if m:
            if cur:
                items.append(cur)
            cur = {"no": int(m.group(1)), "题": "", "原答": "", "续写": "", "备注": ""}
            field = None
            continue
        if cur is None:
            continue
        hit = next((lb for lb in LABELS if line.startswith(lb)), None)
        if hit:
            field = hit[:-1]
            cur[field] = line[len(hit):].strip()
            continue
        # 灰色元信息行（`臂 · N token · 文件`）跳过
        if re.search(r"·\s*\d+\s*token\s*·", line):
            continue
        if field:  # 上一段的续行（用户按了回车）
            cur[field] += "\n" + line
    if cur:
        items.append(cur)
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=str(ROOT / "docs/sft/续写-待改.docx"))
    ap.add_argument("--base", default=str(ROOT / "docs/sft/shen_picked.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "docs/sft/shen_sft_final_v2.jsonl"))
    ap.add_argument("--report", default=str(ROOT / "docs/sft/改了什么.md"))
    args = ap.parse_args()

    base = [json.loads(l) for l in pathlib.Path(args.base).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    ext = load_ext()
    items = parse_docx(pathlib.Path(args.docx))
    print(f"文档里解析到 {len(items)} 条；基准 {len(base)} 条")

    rows, changed, dropped, same = [], [], [], 0
    for it in items:
        n = it["no"]
        if not (1 <= n <= len(base)):
            print(f"  ⚠️ 第 {n} 条超出范围，跳过")
            continue
        orig = base[n - 1]
        orig_ans = orig["answer"]
        mine = match_ext(orig_ans, ext)
        theirs_q = it["题"] or orig["prompt"]
        theirs_a = it["原答"] or orig_ans
        cont = it["续写"].strip()
        note = it["备注"].strip()
        # 用户在文档里用的口头指令，逐条翻译成动作
        DROP_WORDS = ("不要了", "删", "丢掉", "去掉", "别要")
        KEEP_WORDS = ("采纳原文", "原来就挺好", "原文就", "保持原样", "原样")
        if any(w in note for w in DROP_WORDS) or any(w in cont for w in DROP_WORDS):
            dropped.append((n, theirs_q, "文档里写「不要了」"))
            continue
        if any(w in cont for w in KEEP_WORDS):
            final, merge = theirs_a, "original"
        elif cont in (PLACEHOLDER, ""):
            final, merge = theirs_a, "original"
        elif len(cont) >= 40 and len(theirs_a) <= 30:
            # 原答是半句、他又写了一整段（比如 #10 递归、#15 光芯片）⇒ 按「整段替换」处理，
            # 硬拼会变成「递归了，你以后别想…）。递归是指一个函数…」，读起来是断的。
            final, merge = cont, "replace"
        else:
            final, merge = theirs_a + cont, "append"
        rec = {"prompt": fix_prompt(theirs_q),
               "answer": clean_answer(final),
               "_meta": {**orig.get("_meta", {}), "edited": cont != mine or theirs_a != orig_ans,
                         "review_index": n, "note": note, "merge": merge}}
        if not rec["answer"]:
            dropped.append((n, theirs_q, "清洗后答案为空"))
            continue
        rows.append(rec)
        if cont != mine or theirs_a != orig_ans:
            changed.append((n, mine, cont, theirs_a != orig_ans, merge))
        else:
            same += 1

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = [len(r["answer"]) for r in rows]
    print(f"→ {out}：{len(rows)} 条（改动 {len(changed)} · 原样 {same} · 删除 {len(dropped)}）")
    if lens:
        print(f"  答案长度 min {min(lens)} · 中位 {sorted(lens)[len(lens)//2]} · max {max(lens)}")

    lines = ["# 你改了什么（解析结果）", "",
             f"来源 `{pathlib.Path(args.docx).name}` → `{out.name}`。", "",
             f"* 保留 **{len(rows)}** 条（其中你改动 **{len(changed)}** 条、原样 {same} 条）",
             f"* 删除 **{len(dropped)}** 条", ""]
    if changed:
        lines += ["## 改动逐条", "", "| # | 我的续写 | 你改后的 | 处理 |", "|---|---|---|---|"]
        for n, mine, theirs, q_edited, merge in changed:
            m = (mine or "（无）").replace("\n", " ").replace("|", "\\|")[:60]
            t = (theirs or "（清空）").replace("\n", " ").replace("|", "\\|")[:60]
            extra = "（题面/原答也改了）" if q_edited else ""
            lines.append(f"| {n} | {m} | {t} {extra}| {merge} |")
        lines.append("")
    if dropped:
        lines += ["## 删掉的", ""]
        for n, q, why in dropped:
            lines.append(f"* [{n:02d}] {q[:40]} —— {why}")
        lines.append("")
    pathlib.Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print(f"  对照表：{args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
