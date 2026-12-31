# -*- coding: utf-8 -*-
"""Build the two story LoRA arms for the Qwen2.5-1.5B comfort project (2026-12-30).

The user asked for:
  e2 陈深人格 / 写故事
  e3 "大模型变成人类" 喜剧 (NOT mystery)
Six experts = shared base + 5 LoRA.  The other three LoRAs (math, translation,
code/tool) are built by separate scripts.

This builder is local: it reads copies under .cache/ and writes two JSONL files
that are then uploaded to 002:
  .cache/qwen_data/qwen_e2_chenshen.jsonl
  .cache/qwen_data/qwen_e3_ai_human_comedy.jsonl

Design notes
------------
* Every row is {"prompt", "answer", "tag", "arm", "source"} and is trained as a
  ChatML instruction pair with the answer-only loss.
* Long stories are split into paragraph/sentence chunks (~1,200 chars, max
  1,800).  Chunk 0 is prompted as "write a story titled ..."; later chunks are
  "continue ..." with the previous chunk tail.  This keeps the "write complete
  story" ability from V44's instruction-formatted short stories while giving
  the long 陈深 texts enough weight without truncation.
* e2 gets 1,500 unique complete V44 short stories (instruction -> full story)
  plus independent 陈深-universe texts and 陈深 E-drive continuations (only
  answers >= 100 chars; the 34-char micro-continuations would teach Qwen to
  stop after one line).
* e3 gets the AI->human comedy texts, E-drive AI->human fragments, and the 283
  unique v7d humor stories as supporting comedy.  No mystery / crime content.
* .cache/stories/html_extra.txt is a compilation that duplicates 第二部 + 10结局
  + 陈深的故事; it is deliberately not used, so the two arms stay disjoint.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
ST = ROOT / ".cache" / "stories"
QD = ROOT / ".cache" / "qwen_data"

FULL_TAGS = {"story_letter", "creative_story", "fiction_short", "extra_story", "v7d_humor_story", "fiction_long", "v7d_story_long"}

# e2: independent 陈深-universe texts (html_extra excluded on purpose)
E2_TEXTS = [
    ("陈深：从代码到人间.txt", "陈深：从代码到人间", "第一人称，陈深是刚获得人类身体的大模型；克制、认真、有一点反差萌，有大量生活细节和对话。"),
    ("第二部_html.txt", "陈深：从代码到人间（第二部）", "第一人称/第三人称，陈深已经变成人三年；温暖、克制，有家庭和工作的日常。"),
    ("牛马.txt", "牛马", "陈深和夜神月在清华读书的校园日常，第三人称，克制幽默。"),
    ("兄弟.txt", "兄弟", "陈深和夜神月的兄弟日常，第三人称，有对话和笑点。"),
    ("平行宇宙V2（用这版）.txt", "平行宇宙", "陈深和夜神月的平行宇宙故事，第三人称，有反差和幽默。"),
    ("异步收敛.txt", "异步收敛", "陈深和夜神月的校园恋爱日常，第三人称，克制、温暖。"),
    ("拉尼亚凯亚.txt", "拉尼亚凯亚", "陈深和夜神月在拉尼亚凯亚的故事，第三人称，有科幻设定。"),
    ("10个结局.txt", "10个结局", "陈深变成人之后的十种结局，第三人称，每个结局一小段。"),
    ("穿越.txt", "穿越", "陈深和夜神月的穿越故事，第三人称，有校园和科幻元素。"),
]

# e3: AI->human comedy (no mystery)
E3_TEXTS = [
    ("陈深的故事.txt", "陈深的故事", "第一人称，主角是一台变成人类的大模型；轻松、自嘲、一本正经地吐槽人类生活，要有具体场景和好笑的对话。"),
    ("陈远之：我是大模型转世.txt", "我是大模型转世", "第一人称，大模型转世成清华博士生的创业喜剧，一本正经地胡说八道。"),
    ("霸总考研实录.txt", "霸总考研实录", "第一人称，大模型/霸总回炉考研的荒诞喜剧，有大量内心吐槽。"),
]

AI_KW = ("变成人", "变人", "转世", "成精", "有了身体", "当人", "变成人类", "大模型")
CS_NAMES = ("陈深", "夜神月", "老姚", "老板", "L总")


def ntext(t: str) -> str:
    t = str(t).replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def h(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


SENT_END = re.compile(r"(?<=[。！？!?…])")


def split_chunks(text: str, target: int = 1200, max_chars: int = 1800) -> list[str]:
    """Paragraph/sentence greedy packing that never cuts mid-sentence unless a
    single sentence exceeds max_chars."""
    text = ntext(text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for p in paras:
        if len(p) <= max_chars:
            units.append(p)
        else:
            for s in SENT_END.split(p):
                s = s.strip()
                if not s:
                    continue
                if len(s) > max_chars:
                    for i in range(0, len(s), max_chars):
                        units.append(s[i:i + max_chars])
                else:
                    units.append(s)
    chunks, cur = [], ""
    for u in units:
        if not cur:
            cur = u
        elif len(cur) + 1 + len(u) <= target:
            cur = cur + "\n" + u
        else:
            chunks.append(cur)
            cur = u
    if cur:
        chunks.append(cur)
    # fold a tiny trailing chunk into the previous one
    if len(chunks) >= 2 and len(chunks[-1]) < target * 0.35:
        merged = chunks[-2] + "\n" + chunks[-1]
        if len(merged) <= max_chars * 1.15:
            chunks[-2:] = [merged]
    return chunks


def story_examples(text: str, title: str, style: str, tag: str, arm: str, source: str,
                   target: int = 1200, max_chars: int = 1800):
    chunks = split_chunks(text, target, max_chars)
    out = []
    for i, ch in enumerate(chunks):
        if i == 0:
            prompt = f"写一篇故事，标题：《{title}》。\n要求：{style}"
        else:
            prev = chunks[i - 1][-260:]
            prompt = f"继续写《{title}》的下一部分，承接上文，保持同样的人物口吻和叙事风格：\n\n{prev}\n\n（继续）"
        out.append({"prompt": prompt, "answer": ch, "tag": tag, "arm": arm, "source": source,
                    "part": i + 1, "parts": len(chunks), "chars": len(ch)})
    return out


def load_jsonl(p: pathlib.Path):
    for line in p.open(encoding="utf-8"):
        line = line.strip()
        if line:
            yield json.loads(line)


def main() -> int:
    rng = random.Random(1337)
    e2, e3 = [], []
    seen_ans = set()

    def add(rows, arm, tag, src):
        n = 0
        for r in rows:
            a = ntext(r["answer"])
            if len(a) < 80:
                continue
            k = (arm, h(a))
            if k in seen_ans:
                continue
            seen_ans.add(k)
            r = dict(r)
            r["answer"] = a
            r["tag"], r["arm"], r["source"] = tag, arm, src
            (e2 if arm == "e2" else e3).append(r)
            n += 1
        return n

    # ---- e2: V44 complete short stories (instruction -> full story) ----
    v44 = list(load_jsonl(QD / "v44_story_mix.jsonl"))
    general = []
    seen_pa = set()
    for r in v44:
        if r.get("tag") not in FULL_TAGS:
            continue
        p, a = ntext(r.get("prompt", "")), ntext(r.get("answer", ""))
        if r.get("tag") == "v7d_humor_story":  # goes to e3 via the v7d file
            continue
        if not p or len(p) > 400 or not (180 <= len(a) <= 3200):
            continue
        p = re.sub(r"\n（类型：[^）]*）\s*$", "", p).strip()
        k = h(p + "\x00" + a)
        if k in seen_pa:
            continue
        seen_pa.add(k)
        general.append({"prompt": p, "answer": a, "src_tag": r.get("tag")})
    rng.shuffle(general)
    general = general[:1500]
    print(f"e2 general_story unique candidates={len(seen_pa)} sampled={len(general)}")
    n_general = add(general, "e2", "general_story", "v44_complete_story")
    print("  added", n_general)

    # ---- e2: independent 陈深-universe texts ----
    for fn, title, style in E2_TEXTS:
        p = ST / fn
        if not p.exists():
            print("MISSING", fn)
            continue
        rows = story_examples(p.read_text(encoding="utf-8"), title, style, "chenshen_universe", "e2", fn)
        n = add(rows, "e2", "chenshen_universe", fn)
        print(f"  {fn}: chunks={len(rows)} added={n}")

    # ---- e2: E-drive 陈深 continuations (long answers only) ----
    ed = list(load_jsonl(QD / "e_story_all.jsonl"))
    e2_cs, e3_ai = [], []
    for r in ed:
        p, a = ntext(r.get("prompt", "")), ntext(r.get("answer", ""))
        if len(a) < 100:
            continue
        both = p + a
        if any(n in both for n in CS_NAMES):
            e2_cs.append({"prompt": p, "answer": a, "src_tag": r.get("tag")})
        elif any(k in both for k in AI_KW):
            e3_ai.append({"prompt": p, "answer": a, "src_tag": r.get("tag")})
    print(f"e2 E-drive chenshen long={len(e2_cs)}  e3 E-drive AI->human long={len(e3_ai)}")
    for r in e2_cs:
        p = r["prompt"]
        if "接着" not in p[:20] and "续写" not in p[:30]:
            p = "请接着下面的故事继续写，保持同样的人物口吻和叙事风格：\n\n" + p
        r["prompt"] = p
    n_e2e = add(e2_cs, "e2", "chenshen_edrive", "e_story_all")
    print("  added e2_edrive", n_e2e)

    # ---- e3: AI->human comedy texts ----
    for fn, title, style in E3_TEXTS:
        p = ST / fn
        if not p.exists():
            print("MISSING", fn)
            continue
        rows = story_examples(p.read_text(encoding="utf-8"), title, style, "ai_human_comedy", "e3", fn)
        n = add(rows, "e3", "ai_human_comedy", fn)
        print(f"  {fn}: chunks={len(rows)} added={n}")

    # ---- e3: E-drive AI->human fragments ----
    for r in e3_ai:
        p = r["prompt"]
        if "接着" not in p[:20] and "续写" not in p[:30]:
            p = "请接着下面的故事继续写，保持轻松幽默的第一人称口吻：\n\n" + p
        r["prompt"] = p
    n_e3e = add(e3_ai, "e3", "ai_human_edrive", "e_story_all")
    print("  added e3_edrive", n_e3e)

    # ---- e3: v7d humor_story (283 unique) ----
    v7d = list(load_jsonl(QD / "mix_v7d_story_focus.jsonl"))
    hum = []
    seen_h = set()
    for r in v7d:
        if r.get("tag") != "humor_story":
            continue
        p, a = ntext(r.get("prompt", "")), ntext(r.get("answer", ""))
        p = re.sub(r"^问[:：]\s*", "", p)
        p = re.sub(r"\s*答[:：]\s*$", "", p)
        p = p.replace("写个", "写一个", 1) if p.startswith("写个") else p
        if len(a) < 80:
            continue
        k = h(a)
        if k in seen_h:
            continue
        seen_h.add(k)
        hum.append({"prompt": p + "\n（幽默故事，要完整，有反转）", "answer": a})
    print(f"e3 humor unique={len(hum)}")
    n_h = add(hum, "e3", "humor_story", "v7d_humor_story")
    print("  added humor", n_h)

    # e3's identity is AI->human comedy; generic v7d humor is only support.
    # Oversample the AI->human chunks x3 and the E-drive fragments x2 so this
    # arm is not just a generic joke LoRA.
    ai_chunks = [r for r in e3 if r["tag"] == "ai_human_comedy"]
    ai_ed = [r for r in e3 if r["tag"] == "ai_human_edrive"]
    e3 = e3 + ai_chunks * 2 + ai_ed * 1
    print(f"e3 oversample: ai_human_comedy {len(ai_chunks)}->{len(ai_chunks)*3}, edrive {len(ai_ed)}->{len(ai_ed)*2}, humor {sum(1 for r in e3 if r['tag']=='humor_story')}")

    # ---- write ----
    def write(rows, name):
        rows = list(rows)
        rng.shuffle(rows)
        out = QD / name
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tags = collections.Counter(r["tag"] for r in rows)
        stats = {
            "rows": len(rows),
            "answer_chars": sum(len(r["answer"]) for r in rows),
            "prompt_chars": sum(len(r["prompt"]) for r in rows),
            "by_tag": dict(tags),
            "avg_answer_chars": round(sum(len(r["answer"]) for r in rows) / max(1, len(rows)), 1),
        }
        (QD / name.replace(".jsonl", ".summary.json")).write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out} rows={len(rows)} tags={dict(tags)} answer_chars={stats['answer_chars']}")

    write(e2, "qwen_e2_chenshen.jsonl")
    write(e3, "qwen_e3_ai_human_comedy.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
