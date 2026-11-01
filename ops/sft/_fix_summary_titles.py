#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""给 B 站专栏里的「光秃秃总结」题面补上**这章讲什么**（用户 2026-10-31）。

问题
----
`讲讲「4.11 总论」`、`讲讲「2.11 总结」` 这类题面只说了"总结"，没说总结**哪一章的什么**，
模型无从作答，评测也没法判。

修法
----
1. 取编号前缀的章号（`4.11` → `4`）；
2. 在同一桶里找所有 `4.*` 的兄弟标题，剥掉编号后统计**最长公共前缀词**（≥2 字）；
3. 新题面 = `讲讲「第4章 <章名> · 总结」`；
4. 兄弟标题里提取不到 → 用答案首句前 18 字兜底；再不行就删。

产物：就地覆盖 `buckets_final4/` 与 `buckets_final3/` 里对应的 notes_bili，并出报告。
"""
from __future__ import annotations

import json
import pathlib
import re

DIRS = [pathlib.Path("docs/sft/buckets_final4"), pathlib.Path("docs/sft/buckets_final3")]
REPORT = pathlib.Path("docs/sft/_notes_summary_titles.md")
TITLE = re.compile(r"讲讲\s*[「\[](.+?)[」\]]")
NUMPRE = re.compile(r"^(\d+(?:\.\d+)*)\s*")
BARE = ("总论", "总结", "小结", "综述", "概览", "本章小结", "目录", "前言")


def clean_title(t: str) -> str:
    return NUMPRE.sub("", t).strip()


def chapter_of(t: str) -> str | None:
    m = NUMPRE.match(t)
    return m.group(1).split(".")[0] if m else None


def common_prefix(words: list[str]) -> str:
    if not words:
        return ""
    pre = words[0]
    for w in words[1:]:
        i = 0
        while i < min(len(pre), len(w)) and pre[i] == w[i]:
            i += 1
        pre = pre[:i]
        if len(pre) < 2:
            return ""
    return pre


def main() -> int:
    total_fixed = total_dropped = 0
    lines = ["# B 站专栏「总结类」题面补章名（2026-10-31）", "",
             "用户指出：`讲讲「4.11 总论」` 没说总结哪一章的什么。", ""]

    for d in DIRS:
        p = d / "sft_notes_bili.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        # 预扫：每章的标题词表
        chapter_words: dict[str, list[str]] = {}
        for r in rows:
            m = TITLE.search(r["prompt"])
            if not m:
                continue
            t = m.group(1)
            ch = chapter_of(t)
            w = clean_title(t)
            if ch and w:
                chapter_words.setdefault(ch, []).append(w)

        kept, fixed, dropped = [], 0, 0
        for r in rows:
            m = TITLE.search(r["prompt"])
            if not m:
                kept.append(r)
                continue
            t = m.group(1).strip()
            core = clean_title(t)
            if "·" in t:
                core = t.split("·")[-1].strip()
            if core not in BARE:
                kept.append(r)
                continue
            ch = chapter_of(t) or ""
            cand = common_prefix([w for w in chapter_words.get(ch, []) if len(w) >= 3])[:8]
            if not cand:
                first = re.split(r"[。！？；\n]", " ".join(str(r.get("answer") or "").split()))[0]
                #: 在「是/从/在/把/被/，」处截断，避免切在半句
                first = re.split(r"[是从在把被，,]", first)[0].strip()[:10] or first[:10]
                cand = first.strip()
            if len(cand) < 3:
                dropped += 1
                continue
            new_title = f"第{ch}章 {cand} · {core}" if ch else f"{cand} · {core}"
            r["prompt"] = r["prompt"].replace(m.group(0), f"讲讲「{new_title}」")
            fixed += 1
            kept.append(r)

        with open(p, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        total_fixed += fixed
        total_dropped += dropped
        print(f"  {d.name}/sft_notes_bili: {len(rows):,} → {len(kept):,}"
              f"（补章名 {fixed}，删 {dropped}）")
        lines.append(f"* `{d.name}/sft_notes_bili`：{len(rows):,} → {len(kept):,}"
                     f"（补章名 {fixed}，删 {dropped}）")

    lines += ["", f"合计补章名 **{total_fixed}** 条、删 {total_dropped} 条。", "",
              "> 章名取「同章兄弟标题的最长公共前缀」，取不到再用答案首句兜底。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"合计补 {total_fixed} · 删 {total_dropped} · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
