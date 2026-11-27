# -*- coding: utf-8 -*-
"""d5c_eq2 = d5c_eq + 精选补充块（2026-11-27，用户：挑着加，别稀释）。
来源：用户语料（200 菜谱/火锅/北京小吃/wikidata/北京城市）、课程讲义（深学/概率/高数/线代）、
技术笔记、清华 bundle、物理数学、北京生活/美食、生成知识块（公司/大学/常识/急转弯/鸡兔/物品/人物/硬件）。
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import pathlib
import random
import re
import subprocess

CL = pathlib.Path("/root/autodl-tmp/corpus_local")
S = pathlib.Path("/root/autodl-tmp/sft")
OUT = pathlib.Path("/root/autodl-tmp/ladder_d5c_eq2.jsonl")
RND = random.Random(20261127)


def key(q: str, a: str) -> str:
    return hashlib.sha1((q.strip() + "\x00" + a.strip()).encode()).hexdigest()


def load_rows(p, cap: int = 100000) -> list[dict]:
    out: list[dict] = []
    try:
        txt = pathlib.Path(p).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return out
    try:  # 整文件 JSON
        d = json.loads(txt)
        if isinstance(d, dict):
            d = d.get("sft") or d.get("data") or []
        if isinstance(d, list):
            for r in d:
                if isinstance(r, dict) and r.get("prompt") and r.get("answer"):
                    out.append(r)
                    if len(out) >= cap:
                        break
            return out
    except Exception:
        pass
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if isinstance(r, dict) and r.get("prompt") and r.get("answer"):
            out.append(r)
        if len(out) >= cap:
            break
    return out


def main() -> int:
    base: list[dict] = []
    for line in pathlib.Path("/root/autodl-tmp/ladder_d5c_eq.jsonl").open(encoding="utf-8", errors="ignore"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q and a:
            base.append({"prompt": q, "answer": a, "tag": str(r.get("tag") or "?")})
    seen = {key(r["prompt"], r["answer"]) for r in base}
    adds: list[dict] = []

    def push(q, a, tag):
        q = str(q or "").strip()
        a = str(a or "").strip()
        if q and a:
            adds.append({"prompt": q, "answer": a, "tag": tag})

    # 1) 生成知识块
    subprocess.run(["/root/miniconda3/bin/python", "/root/repo/ops/sft/_gen_knowledge_blocks.py"],
                   check=False, capture_output=True)
    kb = pathlib.Path("/root/autodl-tmp/know_blocks")
    for f in sorted(kb.glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            push(r.get("prompt"), r.get("answer"), r.get("tag") or "know_block")
    print("knowledge blocks:", len(adds))

    # 2) 菜谱 200
    n0 = len(adds)
    txt = (CL / "recipes_200.txt").read_text(encoding="utf-8", errors="ignore")
    for line in txt.splitlines():
        m = re.match(r"^\s*\d+\s*([^｜|]+)[｜|](.+)$", line)
        if not m:
            continue
        name = m.group(1).strip()
        steps = m.group(2).strip()
        push(f"「{name}」怎么做？", steps, "recipe")
        push(f"介绍一下{name}的做法。", steps, "recipe")
    print("菜谱:", len(adds) - n0)

    # 3) 火锅/北京小吃 facts 聚合
    def aggregate(path, tag):
        groups = collections.defaultdict(list)
        kws = ["毛肚", "百叶", "黄喉", "鸭肠", "海底捞", "火锅", "烧烤", "红烧肉", "东坡肉", "烤鸭",
               "炸酱面", "豆汁", "焦圈", "卤煮", "爆肚", "炒肝", "驴打滚", "豌豆黄", "老北京小吃", "北京小吃"]
        cnt = 0
        for line in pathlib.Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^问：(.+?)[\s　]+答：(.+)$", line)
            if m:
                push(m.group(1), m.group(2), tag)
                cnt += 1
                continue
            for kw in kws:
                if kw in line:
                    groups[kw].append(line)
                    break
        for kw, lines in groups.items():
            if lines:
                push(f"关于{kw}，有什么值得知道的？", "；".join(lines[:8]) + "。", tag)
                cnt += 1
        return cnt

    n0 = len(adds)
    aggregate(CL / "hotpot_facts.txt", "hotpot")
    aggregate(CL / "bj_food_facts.txt", "bj_food")
    print("火锅/北京小吃:", len(adds) - n0)

    # 4) wikidata 2000 / city-bj 1000
    rows = load_rows(CL / "sft-wikidata.json", 200000)
    RND.shuffle(rows)
    n0 = len(adds)
    for it in rows[:2000]:
        push(it.get("prompt"), it.get("answer"), "wikidata")
    print("wikidata:", len(adds) - n0)
    rows = load_rows(CL / "sft-city-bj.json", 20000)
    n0 = len(adds)
    for it in rows[:1000]:
        push(it.get("prompt"), it.get("answer"), "city_bj")
    print("city-bj:", len(adds) - n0)

    # 5) 讲义笔记（按标题切块，每份最多 250 条）
    def md_sections(path):
        txt = pathlib.Path(path).read_text(encoding="utf-8", errors="ignore")
        parts = re.split(r"\n(?=#{1,3} )", txt)
        out = []
        for p in parts:
            lines = p.strip().splitlines()
            if not lines:
                continue
            head = lines[0].lstrip("# ").strip() or "本节内容"
            body = "\n".join(lines[1:]).strip() or head
            out.append((head, body))
        return out

    n0 = len(adds)
    for md, tag in [("dl_notes.md", "dl_note"), ("prob_notes.md", "math_note"),
                    ("prob_solutions.md", "math_note"), ("calculus_notes.md", "math_note"),
                    ("calculus_exercises.md", "math_note"), ("linalg_notes.md", "math_note"),
                    ("linalg_exercises.md", "math_note")]:
        p = CL / md
        if not p.exists():
            continue
        rows2 = [(f"讲解「{h}」", b[:1800], tag) for h, b in md_sections(p) if len(b) >= 80]
        RND.shuffle(rows2)
        for q, a, t in rows2[:250]:
            push(q, a, t)
    print("讲义笔记:", len(adds) - n0)

    # 6) 技术笔记 + 长文
    n0 = len(adds)
    for f, tag, cap in [("llm-notes-20261122.jsonl", "llm_note", 400),
                        ("tech_debug.jsonl", "tech_note", 800),
                        ("notes_kb.jsonl", "note_kb", 400),
                        ("longform8k_3k.jsonl", "longform", 400)]:
        p = S / f
        if not p.exists():
            continue
        rows2 = load_rows(p, cap * 3)
        RND.shuffle(rows2)
        for r in rows2[:cap]:
            push(r.get("prompt"), r.get("answer"), tag)
    print("技术/长文笔记:", len(adds) - n0)

    # 7) 清华 / 物理数学 / 北京生活美食
    n0 = len(adds)
    tp = S / "_bundle_tsinghua.jsonl.gz"
    if tp.exists():
        rows2 = []
        with gzip.open(tp, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("prompt") and r.get("answer"):
                    rows2.append(r)
        RND.shuffle(rows2)
        for r in rows2[:500]:
            push(r.get("prompt"), r.get("answer"), "tsinghua")
    rows2 = load_rows(S / "domain_mathphys.jsonl", 5000)
    RND.shuffle(rows2)
    for r in rows2[:800]:
        push(r.get("prompt"), r.get("answer"), "math_phys")
    for f in ["bj_general.jsonl", "bj_ext.jsonl", "city_food.jsonl", "food.jsonl"]:
        for r in load_rows(S / f, 2000):
            push(r.get("prompt"), r.get("answer"), "bj_life")
    print("补充块:", len(adds) - n0)

    # 8) 合并去重
    final = list(base)
    added = 0
    for r in adds:
        k = key(r["prompt"], r["answer"])
        if k in seen:
            continue
        seen.add(k)
        final.append(r)
        added += 1
    RND.shuffle(final)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final), encoding="utf-8")
    tags = collections.Counter(r["tag"] for r in final)
    print(f"d5c_eq2: rows={len(final)} base={len(base)} added={added} MB={OUT.stat().st_size/1e6:.0f}")
    print("top:", tags.most_common(15))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
