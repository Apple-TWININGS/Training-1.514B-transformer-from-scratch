#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export the V44a 10-story sample plus the LLM judge as a readable Markdown file."""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="V44a (`reasoning_v44_story.pt`)")
    ap.add_argument("--method", default="贪心解码（无随机采样），`max_new=2000`，`ban=3`（3-gram 重复抑制）。")
    ap.add_argument("--prompt-note", default="5 篇使用 SFT 训练集里出现过的故事标题（`SFT 标题`），5 篇使用全新标题（`新标题`）。"
                                               "统一用同一句 prompt：`写一篇完整的故事，标题：《X》。\\n类型：T。`")
    ap.add_argument("--warning", default="")
    ap.add_argument("--meta", default="", help="JSON with method/prompt_note/warning strings")
    a = ap.parse_args()
    if a.meta:
        meta = json.loads(pathlib.Path(a.meta).read_text(encoding="utf-8"))
        a.method = meta.get("method", a.method)
        a.prompt_note = meta.get("prompt_note", a.prompt_note)
        a.warning = meta.get("warning", a.warning)
    rows = [json.loads(l) for l in open(a.stories, encoding="utf-8") if l.strip()]
    judge = json.loads(pathlib.Path(a.judge).read_text(encoding="utf-8"))
    scores = {r["id"]: r["score"] for r in judge.get("items", []) if r.get("score")}
    comments = {r["id"]: (r["score"] or {}).get("comment", "")
                for r in judge.get("items", [])}
    lines = [
        "# V44a 写的 10 篇故事（2026-12-30）",
        "",
        f"- 模型：{a.model}；未做任何人工润色或删改。",
        f"- 采样设置：{a.method}",
        f"- {a.prompt_note}",
        "- 注意：其中《深夜书店杀人事件》《雾港来信》在 V44 数据里对应长文续写块；这里只借用了标题，"
        "生成时**没有**给续写前文。因此这 10 篇是“按标题新写”，不是复述训练文本。",
        "- 评分是同一个 DeepSeek LLM 判官（0–5 分，fluency / story / instruction / overall），"
        "不是人工评分，也没有多判官校准；单篇分数波动大，只用于快速比较。",
        "",
    ]
    if a.warning:
        lines += [f"> **注意：** {a.warning}", ""]
    if scores:
        valid = [s for s in scores.values() if s]
        def avg(k, ids=None):
            xs = [scores[i][k] for i in (ids if ids is not None else scores) if i in scores]
            return round(statistics.mean(xs), 2) if xs else None
        sft_ids = [f"story:{r['id']}" for r in rows if r.get("kind") == "sft"]
        new_ids = [f"story:{r['id']}" for r in rows if r.get("kind") == "new"]
        lines += [
            "## 判官总览",
            "",
            "| 分组 | n | fluency | story | instruction | overall |",
            "|---|---:|---:|---:|---:|---:|",
            f"| 全部 | {len(valid)} | {avg('fluency')} | {avg('story')} | {avg('instruction')} | {avg('overall')} |",
            f"| SFT 标题 | {len(sft_ids)} | {avg('fluency', sft_ids)} | {avg('story', sft_ids)} | {avg('instruction', sft_ids)} | {avg('overall', sft_ids)} |",
            f"| 新标题 | {len(new_ids)} | {avg('fluency', new_ids)} | {avg('story', new_ids)} | {avg('instruction', new_ids)} | {avg('overall', new_ids)} |",
            "",
        ]
    lines += [
        "## 10 篇目录",
        "",
        "| # | 标题 | 类别 | 要求类型 | 字数 | 判官 overall | 判官评语 |",
        "|---:|---|---|---|---:|---:|---|",
    ]
    for r in rows:
        sid = f"story:{r['id']}"
        s = scores.get(sid) or {}
        kind = "SFT 标题" if r.get("kind") == "sft" else "新标题"
        comment = (comments.get(sid) or "").replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {r['id']} | 《{r['title']}》 | {kind} | {r.get('type', '')} | "
            f"{r.get('chars', len(r.get('story', '')))} | {s.get('overall', '')} | {comment} |")
    lines += ["", "## 正文", ""]
    for r in rows:
        sid = f"story:{r['id']}"
        s = scores.get(sid) or {}
        kind = "SFT 标题" if r.get("kind") == "sft" else "新标题"
        lines += [
            f"### {r['id']}. 《{r['title']}》（{kind}，{r.get('type', '')}，{r.get('chars', len(r.get('story', '')))} 字）",
            "",
        ]
        if s:
            lines += [
                f"> 判官：fluency {s.get('fluency')} · story {s.get('story')} · "
                f"instruction {s.get('instruction')} · overall {s.get('overall')}；"
                f"{s.get('comment', '')}",
                "",
            ]
        lines += [r.get("story", "").strip(), "", "---", ""]
    if scores:
        lines += [
            "## 判官逐项",
            "",
            "| # | 标题 | fluency | story | instruction | overall | 评语 |",
            "|---:|---|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            sid = f"story:{r['id']}"
            s = scores.get(sid) or {}
            comment = (s.get("comment") or "").replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {r['id']} | 《{r['title']}》 | {s.get('fluency', '')} | {s.get('story', '')} | "
                f"{s.get('instruction', '')} | {s.get('overall', '')} | {comment} |")
        lines.append("")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
