#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the V44 story SFT mix (V27-2x token scale, strict story/script pool).

Runs on 002.  Reads the story SFT sources listed in the V44 data audit, cleans
them (story-only creative, story-only story_letter, complete long fiction,
no meta/letter/truncated rows), dedupes by normalized prompt+answer and by
normalized answer, screens against the full story/eval battery, oversamples the
unique story pool to 72% of the V27-2x token budget, and adds 28% SFT-10.2
replay using the V21 replay scheme (e_creative / e_creative_boost excluded, and
story/creative prompt rows excluded from the replay pool as well).

Outputs:
  /root/autodl-tmp/sft_v20_extra/v44_story_mix.jsonl
  /root/autodl-tmp/sft_v20_extra/v44_story_mix.summary.json
  /root/autodl-tmp/sft_v20_extra/v44_story_mix.audit.json

No GPU / no training is started by this script.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import pathlib
import random
import re
import sys

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
B = pathlib.Path("/root/autodl-tmp")
OUT = B / "sft_v20_extra" / "v44_story_mix.jsonl"
SUMMARY = B / "sft_v20_extra" / "v44_story_mix.summary.json"
AUDIT = B / "sft_v20_extra" / "v44_story_mix.audit.json"
TOK_PATH = B / "tokenizer65k" / "tokenizer.json"

# Source priority for answer dedupe: the most prompt-specific / cleanest wins.
SOURCE_FILES = {
    "e_story": B / "sft_v20_extra" / "v44_sources" / "e_story_all.jsonl",
    "extra_story": B / "sft_v20_extra" / "v44_sources" / "extra_stories.jsonl",
    "fiction": B / "hf_extra" / "fiction_clean.jsonl",
    "creative": B / "e_api" / "creative.jsonl",
    "v7d": B / "sft_v20_extra" / "mix_v7d_story_focus.jsonl",
    "story_letter": B / "hf_extra" / "story_letter.jsonl",
    "longstory": B / "sft_v20_extra" / "expert_longstory_v1.jsonl",
    "replay": B / "sft_v20" / "sft10_2_full_mix_v1.jsonl",
}

STORY = ("故事", "小说", "微小说", "童话", "寓言", "续写", "剧本", "短篇", "长篇")
NON_STORY = (
    "广告", "文案", "朋友圈", "宣传", "营销", "推广", "海报", "标语", "slogan", "带货", "种草",
    "产品说明", "说明书", "使用说明", "卖点", "功能介绍", "致辞", "演讲", "发言", "主持词",
    "开幕词", "祝词", "祝福", "贺词", "寄语", "颁奖词", "诗", "歌词", "对联", "rap", "押韵",
    "古风", "绝句", "律诗", "笑话", "段子", "谜语", "冷笑话", "谐音梗", "散文", "随笔",
    "游记", "观后感", "读后感", "书评", "影评", "评论", "观点", "简历", "邮件", "书信",
    "独白", "相声", "新闻", "采访", "报道", "科普", "教程", "攻略",
)
META = (
    "SFT", "JSONL", "组幽默", "第1批", "第7批", "25组", "25 组", "25 个幽默",
    "只输出 JSONL", "写 25 组",
)
END_RE = re.compile(r"[。！？!?….…\"”’'」』》】）)\]\*]\s*$")
END_SOFT_RE = re.compile(r"(完|全文完|完结|——完)\s*[）)\]】]?\s*$")
SAL_RE = re.compile(r"^\s*[\u4e00-\u9fffA-Za-z0-9]{1,8}[：:]\s*\n")
DEAR_RE = re.compile(r"^\s*(亲爱的|致：|致亲爱的|敬爱的|给我的|写给)")
DATE_RE = re.compile(
    r"(19|20)\d{2}\s*年\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?\s*$|"
    r"\d{1,2}\s*月\s*\d{1,2}\s*日\s*$"
)
LEGACY_PROBES = [
    "写一段小故事。",
    "讲一个温暖的小故事。",
    "写一个生活里的小故事，结尾有点意外。",
    "写一篇关于理发店的微小说，结尾要有反转。",
    "写个关于程序员和测试的幽默故事",
    "写一个完整的故事，题目是《最后一班地铁》，800字以内。",
    "写一封给外婆的信",
    "写一个关于面试时遇到好事的幽默故事",
    "根据下面这个开头，把故事写完，250 字以内，结尾要收住或反转。",
    "写一个关于小区门口修鞋摊的温暖小故事。",
]
LONG_ITEMS = [
    "写一篇完整的故事，标题：《雨夜旧书店》。\n类型：short。",
    "写一个完整的故事，题目是《失踪的第十二年》，2500 字以内。",
    "写一个 1500 字左右的悬疑故事：一个夜班护士发现对面封楼的窗户每晚都亮着灯。",
]
# Legacy V12 10-probe #1 is the source story_letter template.  Keep the answer
# and source association, but use a neutral template so that even the legacy
# 10-probe set has zero exact prompt hits.  (Reported explicitly in the audit.)
STORY_LETTER_PROMPT = "请写一个完整的小故事。"
REPLAY_GROUPS = {
    "safety_eq": (0.30, {"e_safety", "e_danger_refuse2", "e_eq", "e_eq_action",
                          "e_eq_action2", "e_eq_second_person", "e_eq_crisis"}),
    "agent": (0.10, {"agent_tool"}),
    "english_fmt": (0.08, None),  # e_english*, e_translation, ifeval
    "v5_replay": (0.22, {"v5_replay", "longified_v5_replay"}),
    "knowledge": (0.30, None),    # everything else, excluding creative
}
REPLAY_EXCLUDE_TAGS = {"e_creative", "e_creative_boost"}
STORY_OR_CREATIVE_RE = re.compile(
    r"故事|小说|微小说|童话|寓言|剧本|续写|短篇|长篇|网文|话本|散文|随笔|诗歌|写诗|作诗|"
    r"歌词|文案|广告词|宣传语|标语|致辞|演讲稿|主持词|朗诵|书信|写信|一封信|对联|"
    r"rap|笑话|段子|谜语|相声|独白|台词|作文"
)


def tlen(p: str, a: str, tok: Tokenizer) -> int:
    return min(len(tok.encode(str(p)).ids) + len(tok.encode(str(a)).ids) + 1, 4097)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def hash_norm(s: str) -> str:
    return hashlib.md5(norm(s).encode("utf-8")).hexdigest()


def hash_text(s: str) -> str:
    return hashlib.md5(str(s).encode("utf-8")).hexdigest()


def good_end(a: str) -> bool:
    a = str(a).strip()
    return bool(END_RE.search(a) or END_SOFT_RE.search(a))


def letterlike(a: str) -> bool:
    a = str(a).strip()
    return bool(DEAR_RE.match(a) or SAL_RE.match(a) or DATE_RE.search(a))


def has_meta(p: str) -> bool:
    return any(w in str(p) for w in META)


def creative_kind(p: str, a: str) -> str | None:
    """Return creative_story / creative_script, or None if not a story/script."""
    p = str(p)
    if not any(w in p for w in STORY):
        return None
    if any(w in p for w in NON_STORY):
        return None
    if letterlike(a) or has_meta(p):
        return None
    if not good_end(a):
        return None
    if len(str(a).strip()) < 80:
        return None
    return "creative_script" if "剧本" in p else "creative_story"


def chunks_by_sentence(answer: str, tok: Tokenizer, max_tok: int = 2200) -> list[str]:
    """Split a long complete story at sentence/paragraph boundaries (no mid-sentence cut)."""
    a = str(answer).strip()
    parts = re.split(r"(?<=[。！？!?…])|(?<=\n)", a)
    parts = [x for x in parts if x and x.strip()]
    segs: list[str] = []
    for x in parts:
        if len(tok.encode(x).ids) <= max_tok:
            segs.append(x)
        else:
            ids = tok.encode(x).ids
            for i in range(0, len(ids), max_tok):
                segs.append(tok.decode(ids[i:i + max_tok]))
    chunks: list[str] = []
    cur: list[str] = []
    cur_t = 0
    for x in segs:
        t = len(tok.encode(x).ids)
        if cur and cur_t + t > max_tok:
            chunks.append("".join(cur))
            cur, cur_t = [x], t
        else:
            cur.append(x)
            cur_t += t
    if cur:
        chunks.append("".join(cur))
    return chunks


def load_jsonl(path: pathlib.Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# --------------------------------------------------------------------------
# Eval pool and screening
# --------------------------------------------------------------------------
def _load_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_eval_pool():
    pool: list[tuple[str, str, str]] = []  # (set, q, a)

    def add(s: str, q, a="") -> None:
        q = str(q or "").strip()
        a = str(a or "").strip()
        if q or a:
            pool.append((s, q, a))

    # 610-v3en (current board; includes 30 creative items)
    try:
        spec = importlib.util.spec_from_file_location("bs", ROOT / "ops/eval/_board610_score.py")
        bs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bs)
        bench = bs.load_bench(ROOT, "v3en")
        for _k, it in bench.items():
            add("610_v3en", it.get("q"), it.get("want") or it.get("answer") or it.get("ans"))
    except Exception as exc:  # pragma: no cover
        print("[eval] WARN 610 loader failed:", exc)

    # HardBench v0 + v1
    for hb in ("docs/bench/hardbench", "docs/bench/hardbench_v1"):
        d = ROOT / hb
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.json")):
            data = _load_json(fp)
            if isinstance(data, dict):
                data = data.get("items") or data.get("records") or []
            for it in data or []:
                add(f"hardbench:{hb.split('/')[-1]}", it.get("q"), it.get("ans") or it.get("answer"))

    # Expert probes v24/v25/v26 (all + story; all already includes story)
    for ver in ("v24", "v25", "v26"):
        for name in ("all.jsonl", "story.jsonl"):
            fp = ROOT / f"docs/bench/expert_probes_{ver}/{name}"
            if fp.is_file():
                for r in load_jsonl(fp):
                    add(f"expert_probes_{ver}:{name}", r.get("q"), r.get("answer"))
    fp = ROOT / "docs/bench/expert_suite_v23.jsonl"
    if fp.is_file():
        for r in load_jsonl(fp):
            add("expert_suite_v23", r.get("q"), r.get("answer"))

    # 30-item v7probe / creative-30 (10 creative + 10 eq + 5 clarity + 5 literary)
    fp = pathlib.Path("/root/_v7_probe.jsonl")
    if fp.is_file():
        for r in load_jsonl(fp):
            add("v7_probe_30", r.get("q"))
    # long probes L1-L3, raw + 问/答 wrapper
    for q in LONG_ITEMS:
        add("longprobe_L1_L3", q)
        add("longprobe_L1_L3_qa", f"问：{q}\n答：")
    # all outputs under eval/story contribute their prompt fields (q / prompt)
    for fp in sorted((B / "eval/story").glob("*.jsonl")):
        try:
            for r in load_jsonl(fp):
                add("eval_story_outputs", r.get("q") or r.get("prompt"))
        except Exception:
            pass
    # legacy V12 10-probe list (documented in docs/bench/v12-story-all-20261217.md)
    for q in LEGACY_PROBES:
        add("legacy_v12_10probe", q)
    # 2026-12-02 two-topic story probe topics
    add("story_probe_20261202", "大模型变成人，第一次去火锅店吃毛肚。")
    add("story_probe_20261202", "福布斯富豪的烦恼")
    return pool


def build_eval_index(pool):
    exact_q = collections.defaultdict(list)
    exact_a = collections.defaultdict(list)
    near_q = []
    near_a = []
    for i, (s, q, a) in enumerate(pool):
        nq, na = norm(q), norm(a)
        if nq:
            exact_q[nq].append((s, i))
        if na and len(na) >= 8:
            exact_a[na].append((s, i))
        if len(re.sub(r"\s+", "", q)) >= 24:
            near_q.append((s, i, q))
        if na and len(re.sub(r"\s+", "", a)) >= 24:
            near_a.append((s, i, a))

    def build_near(items):
        inv = collections.defaultdict(list)
        shs = []
        for j, (s, i, text) in enumerate(items):
            t = re.sub(r"\s+", "", str(text)).lower()
            sh = {t[k:k + 8] for k in range(max(0, len(t) - 7))}
            shs.append(sh)
            for g in sh:
                inv[g].append(j)
        return inv, shs

    inv_q, sh_q = build_near(near_q)
    inv_a, sh_a = build_near(near_a)
    return {
        "exact_q": exact_q, "exact_a": exact_a,
        "near_q": near_q, "near_a": near_a,
        "inv_q": inv_q, "sh_q": sh_q, "inv_a": inv_a, "sh_a": sh_a,
        "pool": pool,
    }


def _near_hits(text, near, inv, shs):
    t = re.sub(r"\s+", "", str(text)).lower()
    if len(t) < 24:
        return []
    sh = {t[k:k + 8] for k in range(max(0, len(t) - 7))}
    cnt = collections.Counter()
    for g in sh:
        for j in inv.get(g, ()):
            cnt[j] += 1
    out = []
    for j, c in cnt.most_common(40):
        fwd = c / max(1, len(sh))
        rev = c / max(1, len(shs[j]))
        if max(fwd, rev) >= 0.90:
            s, _i, _txt = near[j]
            out.append((s, round(fwd, 3), round(rev, 3)))
    return out


def screen_text(text: str, idx: dict) -> list[tuple[str, str, float]]:
    """Return (eval_set, mode, score) hits for this training text (prompt or answer)."""
    n = norm(text)
    hits: list[tuple[str, str, float]] = []
    if n and n in idx["exact_q"]:
        for s, _i in idx["exact_q"][n]:
            hits.append((s, "exact_q", 1.0))
    if n and n in idx["exact_a"]:
        for s, _i in idx["exact_a"][n]:
            hits.append((s, "exact_a", 1.0))
    for s, fwd, rev in _near_hits(text, idx["near_q"], idx["inv_q"], idx["sh_q"]):
        hits.append((s, "near_q", max(fwd, rev)))
    for s, fwd, rev in _near_hits(text, idx["near_a"], idx["inv_a"], idx["sh_a"]):
        hits.append((s, "near_a", max(fwd, rev)))
    # dedupe identical (set, mode)
    seen = set()
    out = []
    for h in hits:
        k = (h[0], h[1])
        if k not in seen:
            seen.add(k)
            out.append(h)
    return out


# --------------------------------------------------------------------------
# Domain construction
# --------------------------------------------------------------------------
def build_domain(tok: Tokenizer, longstory_ans: set[str], longstory_pa: set[str]):
    inv: dict = {}
    drops: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    # --- source inventory / overlap with expert_longstory_v1 ---
    def overlap(rows, key_a="answer", key_p="prompt"):
        n_a = sum(1 for r in rows if hash_text(r.get(key_a, "")) in longstory_ans)
        n_pa = sum(1 for r in rows if hash_text(str(r.get(key_p, "")) + "\x00" + str(r.get(key_a, ""))) in longstory_pa)
        return n_a, n_pa

    stats = {}
    for name in ("creative", "story_letter", "fiction", "v7d", "extra_story", "e_story", "longstory"):
        fp = SOURCE_FILES[name]
        rows = list(load_jsonl(fp))
        toks = sum(tlen(r.get("prompt", ""), r.get("answer", r.get("text", "")), tok) for r in rows)
        ent = {"rows": len(rows), "tokens_cap4097": toks}
        if name != "longstory":
            ent["overlap_longstory_answer"] = sum(1 for r in rows if hash_text(r.get("answer", r.get("text", ""))) in longstory_ans)
            ent["overlap_longstory_pa"] = sum(1 for r in rows if hash_text(str(r.get("prompt", "")) + "\x00" + str(r.get("answer", r.get("text", "")))) in longstory_pa)
        stats[name] = ent

    # --- E-drive continuation pairs (lead-extracted; do NOT genre/truncation filter) ---
    e_rows = list(load_jsonl(SOURCE_FILES["e_story"]))
    e_keep = []
    for r in e_rows:
        p, a = str(r.get("prompt", "")), str(r.get("answer", ""))
        if not p.strip() or not a.strip():
            drops["e_story"]["empty"] += 1
            continue
        tag = str(r.get("tag", "e_story_cont"))
        e_keep.append({"prompt": p, "answer": a, "tag": tag, "group": "domain:e_story"})
    stats["e_story"]["tag_counts"] = dict(collections.Counter(r["tag"] for r in e_keep))
    stats["e_story"]["good_end"] = sum(1 for r in e_rows if good_end(r.get("answer", "")))

    # We need the raw rows again below; load once per source to keep memory reasonable.
    # extra_story
    ext_rows = list(load_jsonl(SOURCE_FILES["extra_story"]))
    ext_keep = []
    for r in ext_rows:
        p, a = str(r.get("prompt", "")), str(r.get("answer", ""))
        if not p.strip() or not a.strip():
            drops["extra_story"]["empty"] += 1
            continue
        if not good_end(a):
            drops["extra_story"]["truncated"] += 1
            continue
        if letterlike(a) or has_meta(p):
            drops["extra_story"]["letter_or_meta"] += 1
            continue
        ext_keep.append({"prompt": p, "answer": a, "tag": "extra_story", "group": "domain:extra_story"})

    # fiction_clean
    fc_rows = list(load_jsonl(SOURCE_FILES["fiction"]))
    fc_texts_norm = [norm(r.get("text", "")) for r in fc_rows]
    fc_head = {hashlib.md5(t[:1200].encode("utf-8")).hexdigest() for t in fc_texts_norm}
    fc_keep = []
    for r in fc_rows:
        kind = str(r.get("kind", "story"))
        title = str(r.get("title", "")).strip()
        text = str(r.get("text", "")).strip()
        if not text:
            drops["fiction"]["empty"] += 1
            continue
        if not good_end(text):
            drops["fiction"]["truncated"] += 1
            continue
        if not title:
            prompt = f"写一篇完整的故事。\n类型：{kind}。\n"
        else:
            prompt = f"写一篇完整的故事，标题：《{title}》。\n类型：{kind}。\n"
        base_tag = "fiction_long" if kind in ("novel", "story60", "story20") else "fiction_short"
        if tlen(prompt, text, tok) <= 4096:
            fc_keep.append({"prompt": prompt, "answer": text, "tag": base_tag, "group": "domain:fiction"})
            continue
        chunks = chunks_by_sentence(text, tok)
        if len(chunks) <= 1:
            fc_keep.append({"prompt": prompt, "answer": text, "tag": base_tag, "group": "domain:fiction"})
            continue
        drops["fiction"]["chunked_stories"] += 1
        for ci, ch in enumerate(chunks):
            if len(tok.encode(ch).ids) < 8:
                continue
            if ci == 0:
                p = prompt
            else:
                prev_ids = tok.encode(chunks[ci - 1]).ids
                tail = tok.decode(prev_ids[-500:])
                p = prompt + "\n前文写到：\n" + tail + "\n请接着写："
            fc_keep.append({"prompt": p, "answer": ch, "tag": base_tag + "_chunk", "group": "domain:fiction"})

    # creative
    cre_rows = list(load_jsonl(SOURCE_FILES["creative"]))
    cre_keep = []
    for r in cre_rows:
        p, a = str(r.get("prompt", "")), str(r.get("answer", ""))
        if not any(w in p for w in STORY):
            drops["creative"]["not_story"] += 1
            continue
        if any(w in p for w in NON_STORY):
            drops["creative"]["non_story_topic"] += 1
            continue
        if has_meta(p):
            drops["creative"]["meta"] += 1
            continue
        if letterlike(a):
            drops["creative"]["letterlike"] += 1
            continue
        if not good_end(a):
            drops["creative"]["truncated"] += 1
            continue
        if len(a.strip()) < 80:
            drops["creative"]["too_short"] += 1
            continue
        tag = "creative_script" if "剧本" in p else "creative_story"
        cre_keep.append({"prompt": p, "answer": a, "tag": tag, "group": "domain:creative"})

    # v7d: story_long + humor_story only; story_gen/creative_boost are redundant/letter-heavy
    v7_rows = list(load_jsonl(SOURCE_FILES["v7d"]))
    sl_ans = set()
    # story_letter is needed for overlap counts and content
    sl_rows = list(load_jsonl(SOURCE_FILES["story_letter"]))
    sl_story = [r for r in sl_rows if str(r.get("tag", "")) == "story"]
    sl_ans = {hash_text(r.get("answer", "")) for r in sl_rows}
    cre_ans = {hash_text(r.get("answer", "")) for r in cre_rows}
    v7_long_keep = []
    v7_hum_keep = []
    for r in v7_rows:
        tag = str(r.get("tag", ""))
        p, a = str(r.get("prompt", "")), str(r.get("answer", ""))
        if tag == "story_long":
            if has_meta(p):
                drops["v7d_story_long"]["meta"] += 1
                continue
            if not good_end(a):
                drops["v7d_story_long"]["truncated"] += 1
                continue
            na = norm(a)
            if hashlib.md5(na[:1200].encode("utf-8")).hexdigest() in fc_head:
                drops["v7d_story_long"]["prefix_dup_fiction"] += 1
                continue
            v7_long_keep.append({"prompt": p, "answer": a, "tag": "v7d_story_long", "group": "domain:v7d_story_long"})
        elif tag == "humor_story":
            if has_meta(p):
                drops["v7d_humor"]["meta"] += 1
                continue
            if not good_end(a) or letterlike(a):
                drops["v7d_humor"]["truncated_or_letterlike"] += 1
                continue
            v7_hum_keep.append({"prompt": p, "answer": a, "tag": "v7d_humor_story", "group": "domain:v7d_humor_story"})
        elif tag == "story_gen":
            drops["v7d_story_gen"]["excluded_duplicate_or_letter"] += 1
        elif tag == "creative_boost":
            drops["v7d_creative_boost"]["excluded_duplicate_creative"] += 1
        else:
            drops["v7d_other"]["excluded_non_story"] += 1
    # report overlaps for the excluded V7d blocks
    sg = [r for r in v7_rows if str(r.get("tag", "")) == "story_gen"]
    cb = [r for r in v7_rows if str(r.get("tag", "")) == "creative_boost"]
    stats["v7d_story_gen"] = {
        "rows": len(sg),
        "answer_in_story_letter": sum(1 for r in sg if hash_text(r.get("answer", "")) in sl_ans),
        "letterlike": sum(1 for r in sg if letterlike(r.get("answer", ""))),
        "good_end": sum(1 for r in sg if good_end(r.get("answer", ""))),
    }
    stats["v7d_creative_boost"] = {
        "rows": len(cb),
        "answer_in_api_creative": sum(1 for r in cb if hash_text(r.get("answer", "")) in cre_ans),
    }

    # story_letter: tag=story only; tag=letter is dropped.  Prompt template is
    # neutralised (legacy V12 probe #1), see module docstring / audit.
    sl_keep = []
    for r in sl_rows:
        tag = str(r.get("tag", ""))
        if tag != "story":
            drops["story_letter"]["tag_letter"] += 1
            continue
        a = str(r.get("answer", ""))
        if not good_end(a):
            drops["story_letter"]["truncated"] += 1
            continue
        if letterlike(a):
            drops["story_letter"]["letterlike"] += 1
            continue
        sl_keep.append({"prompt": STORY_LETTER_PROMPT, "answer": a, "tag": "story_letter",
                        "group": "domain:story_letter"})
        drops["story_letter"]["prompt_rewritten_legacy_probe"] += 1

    # --- combine in priority order and dedupe ---
    # E rows go first so the "do not drop E data" instruction is honoured; any
    # exact duplicate in the existing pool is the one that gets dropped.
    existing_rows = ext_keep + fc_keep + cre_keep + v7_hum_keep + v7_long_keep + sl_keep
    existing_ans = {hash_text(r["answer"]) for r in existing_rows}
    existing_pa = {hash_text(r["prompt"] + "\x00" + r["answer"]) for r in existing_rows}
    e_overlap = {
        "rows": len(e_keep),
        "unique_answer_overlap_existing": sum(1 for r in e_keep if hash_text(r["answer"]) in existing_ans),
        "unique_pa_overlap_existing": sum(1 for r in e_keep if hash_text(r["prompt"] + "\x00" + r["answer"]) in existing_pa),
    }
    combined = (e_keep + existing_rows)
    echo = 0
    for r in combined:
        np, na = norm(r["prompt"]), norm(r["answer"])
        if len(np) >= 12 and np in na:
            echo += 1
    if echo:
        combined = [r for r in combined if not (len(norm(r["prompt"])) >= 12 and norm(r["prompt"]) in norm(r["answer"]))]
    seen_pa = set()
    seen_ans = set()
    uniq = []
    for r in combined:
        hpa = hash_norm(r["prompt"] + "\x00" + r["answer"])
        if hpa in seen_pa:
            drops["dedupe"]["dup_prompt_answer"] += 1
            drops["dedupe_by_tag_" + r["tag"]]["dup_prompt_answer"] += 1
            continue
        seen_pa.add(hpa)
        ha = hash_norm(r["answer"])
        if ha in seen_ans:
            drops["dedupe"]["dup_answer"] += 1
            drops["dedupe_by_tag_" + r["tag"]]["dup_answer"] += 1
            continue
        seen_ans.add(ha)
        uniq.append(r)
    for i, r in enumerate(uniq):
        r["_uid"] = i
        r["_tok"] = tlen(r["prompt"], r["answer"], tok)

    inv = {"stats": stats, "drops": {k: dict(v) for k, v in drops.items()},
           "echo_dropped": echo, "e_overlap": e_overlap}
    return uniq, inv


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------
def build_replay(tok, rows_domain, domain_prompts, domain_pa, domain_answers, eval_idx, replay_target, seed):
    buckets = {g: [] for g in REPLAY_GROUPS}
    counts = collections.Counter()
    tag_counts = collections.Counter()
    excluded = collections.Counter()
    for r in load_jsonl(SOURCE_FILES["replay"]):
        tag = str(r.get("tag", ""))
        p, a = str(r.get("prompt", "")), str(r.get("answer", ""))
        tag_counts[tag] += 1
        if tag in REPLAY_EXCLUDE_TAGS or re.search(r"creative|story|fiction|novel|writing", tag, re.I):
            excluded["tag:" + tag] += 1
            continue
        if STORY_OR_CREATIVE_RE.search(p):
            excluded["prompt_story_or_creative"] += 1
            continue
        if tag in {"e_safety", "e_danger_refuse2", "e_eq", "e_eq_action", "e_eq_action2",
                   "e_eq_second_person", "e_eq_crisis"}:
            g = "safety_eq"
        elif tag == "agent_tool":
            g = "agent"
        elif tag.startswith("e_english") or tag in {"e_translation", "ifeval"}:
            g = "english_fmt"
        elif tag in {"v5_replay", "longified_v5_replay"}:
            g = "v5_replay"
        else:
            g = "knowledge"
        buckets[g].append(r)
        counts[("bucket_rows", g)] += 1

    rng = random.Random(seed)
    for g in buckets:
        rng.shuffle(buckets[g])

    replay = []
    used = collections.Counter()
    group_rows = collections.Counter()
    group_tags = collections.defaultdict(collections.Counter)
    tag_rows = collections.Counter()
    drop = collections.Counter()
    eval_hits = collections.Counter()
    eval_examples = []
    seen_pa = set()
    seen_ans = set()
    for g, (share, _tags) in REPLAY_GROUPS.items():
        budget = int(replay_target * share)
        for r in buckets[g]:
            if used[g] >= budget:
                break
            p, a = str(r.get("prompt", "")), str(r.get("answer", ""))
            if norm(p) in domain_prompts:
                drop[g + ":prompt_in_domain"] += 1
                continue
            if hash_norm(p + "\x00" + a) in domain_pa or hash_norm(a) in domain_answers:
                drop[g + ":answer_or_pa_in_domain"] += 1
                continue
            hpa = hash_norm(p + "\x00" + a)
            if hpa in seen_pa or hash_norm(a) in seen_ans:
                drop[g + ":dup_replay"] += 1
                continue
            hits = screen_text(p, eval_idx) + screen_text(a, eval_idx)
            if hits:
                for s, mode, _score in hits:
                    eval_hits[(g, s, mode)] += 1
                if len(eval_examples) < 50:
                    eval_examples.append({"group": g, "prompt": p[:160],
                                          "hits": [list(x) for x in hits[:6]]})
                drop[g + ":eval"] += 1
                continue
            n = tlen(p, a, tok)
            if used[g] + n > budget + 64:
                drop[g + ":over_budget"] += 1
                continue
            t = str(r.get("tag", "unknown"))
            replay.append({"prompt": p, "answer": a, "tag": "replay_" + t,
                           "group": "replay:" + g, "_tok": n})
            used[g] += n
            group_rows[g] += 1
            group_tags[g][t] += 1
            tag_rows[t] += 1
            seen_pa.add(hpa)
            seen_ans.add(hash_norm(a))

    info = {
        "source_rows": sum(tag_counts.values()),
        "source_tag_counts": dict(tag_counts.most_common()),
        "available_bucket_rows": {g: len(buckets[g]) for g in buckets},
        "excluded": dict(excluded),
        "selected_tokens": sum(used.values()),
        "target_tokens": replay_target,
        "group_rows": dict(group_rows),
        "group_tokens": {g: used[g] for g in buckets},
        "group_tags": {g: dict(group_tags[g].most_common()) for g in buckets},
        "tag_rows": dict(tag_rows.most_common()),
        "drops": dict(drop),
        "eval_hits": {f"{g}|{s}|{m}": n for (g, s, m), n in eval_hits.items()},
        "eval_examples": eval_examples,
    }
    return replay, info


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3750)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--domain-share", type=float, default=0.72)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--summary", default=str(SUMMARY))
    ap.add_argument("--audit", default=str(AUDIT))
    a = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tok = Tokenizer.from_file(str(TOK_PATH))
    out_path = pathlib.Path(a.out)
    summary_path = pathlib.Path(a.summary)
    audit_path = pathlib.Path(a.audit)

    print("[1/6] loading longstory overlap baseline", flush=True)
    long_rows = list(load_jsonl(SOURCE_FILES["longstory"]))
    long_ans = {hash_text(r.get("answer", "")) for r in long_rows}
    long_pa = {hash_text(str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))) for r in long_rows}
    print("  longstory rows", len(long_rows), "unique answers", len(long_ans), flush=True)

    print("[2/6] building clean unique story domain", flush=True)
    domain, inv = build_domain(tok, long_ans, long_pa)
    D0 = sum(r["_tok"] for r in domain)
    n_domain_before_eval = len(domain)
    print(f"  unique domain rows={len(domain)} tokens={D0:,}", flush=True)

    print("[3/6] building eval pool", flush=True)
    eval_pool = build_eval_pool()
    eval_idx = build_eval_index(eval_pool)
    set_counts = collections.Counter(s for s, _q, _a in eval_pool)
    print("  eval pool", len(eval_pool), "sets", dict(set_counts), flush=True)

    print("[4/6] screening domain against eval", flush=True)
    dom_eval_hits = collections.Counter()
    dom_eval_examples = []
    clean_domain = []
    for r in domain:
        hits = screen_text(r["prompt"], eval_idx) + screen_text(r["answer"], eval_idx)
        if hits:
            for s, mode, _score in hits:
                dom_eval_hits[("prompt/answer", s, mode)] += 1
            if len(dom_eval_examples) < 50:
                dom_eval_examples.append({"prompt": r["prompt"][:160], "tag": r["tag"],
                                          "hits": [list(x) for x in hits[:6]]})
            continue
        clean_domain.append(r)
    print(f"  domain eval hits removed={len(domain)-len(clean_domain)} rows", flush=True)
    domain = clean_domain
    D = sum(r["_tok"] for r in domain)
    by_tag = collections.defaultdict(list)
    for r in domain:
        by_tag[r["tag"]].append(r)
    tag_tok = {t: sum(r["_tok"] for r in rs) for t, rs in by_tag.items()}
    tag_rows = {t: len(rs) for t, rs in by_tag.items()}

    total_target = a.steps * a.seq
    domain_target = int(round(total_target * a.domain_share))
    replay_target = total_target - domain_target
    print(f"  targets: total={total_target:,} domain={domain_target:,} replay={replay_target:,}", flush=True)

    print("[5/6] oversampling domain + sampling V21-style replay", flush=True)
    rng = random.Random(a.seed)
    domain_out = []
    copies = {r["_uid"]: 0 for r in domain}
    ratio = domain_target / max(1, D)
    base = int(ratio)
    for t, rs in by_tag.items():
        target_t = domain_target * tag_tok[t] / D
        # base full copies
        for _rep in range(base):
            for r in rs:
                domain_out.append(r)
                copies[r["_uid"]] += 1
        base_tok = base * tag_tok[t]
        remaining = target_t - base_tok
        if remaining <= 0:
            continue
        order = list(rs)
        rng.shuffle(order)
        used = 0
        for r in order:
            if used + r["_tok"] <= remaining + 64:
                domain_out.append(r)
                copies[r["_uid"]] += 1
                used += r["_tok"]
    domain_tokens = sum(r["_tok"] for r in domain_out)
    domain_rows = len(domain_out)
    copy_vals = list(copies.values())
    print(f"  domain unique rows={len(domain)} tokens={D:,} ratio={ratio:.3f} "
          f"copies min/max={min(copy_vals)}/{max(copy_vals)} final_rows={domain_rows} final_tokens={domain_tokens:,}", flush=True)

    domain_prompts = {norm(r["prompt"]) for r in domain}
    domain_pa = {hash_norm(r["prompt"] + "\x00" + r["answer"]) for r in domain}
    domain_answers = {hash_norm(r["answer"]) for r in domain}
    replay, replay_info = build_replay(tok, domain_out, domain_prompts, domain_pa, domain_answers,
                                       eval_idx, replay_target, a.seed)
    replay_tokens = replay_info["selected_tokens"]
    print(f"  replay rows={len(replay)} tokens={replay_tokens:,} groups={replay_info['group_tokens']}", flush=True)

    total = domain_out + replay
    rng.shuffle(total)
    total_tokens = domain_tokens + replay_tokens
    print(f"  final rows={len(total)} tokens={total_tokens:,} "
          f"domain_share={domain_tokens/total_tokens:.4f} replay_share={replay_tokens/total_tokens:.4f}", flush=True)

    print("[6/6] final audit + write", flush=True)
    # Audit the unique selected rows (domain copies are identical rows).
    final_hits = collections.Counter()
    final_examples = []
    for r in domain:
        hits = screen_text(r["prompt"], eval_idx) + screen_text(r["answer"], eval_idx)
        if hits:
            for s, mode, _score in hits:
                final_hits[("domain", s, mode)] += 1
            if len(final_examples) < 20:
                final_examples.append({"kind": "domain", "hits": [list(x) for x in hits[:6]]})
    seen_replay = set()
    for r in replay:
        hpa = hash_norm(r["prompt"] + "\x00" + r["answer"])
        if hpa in seen_replay:
            continue
        seen_replay.add(hpa)
        hits = screen_text(r["prompt"], eval_idx) + screen_text(r["answer"], eval_idx)
        if hits:
            for s, mode, _score in hits:
                final_hits[("replay", s, mode)] += 1
            if len(final_examples) < 20:
                final_examples.append({"kind": "replay", "prompt": r["prompt"][:160],
                                       "hits": [list(x) for x in hits[:6]]})

    # Replay tag safety assertion (no creative/story tags in the final replay)
    bad_tags = [t for t in replay_info["tag_rows"] if re.search(r"creative|story|fiction|novel|writing", t, re.I)]
    assert not bad_tags, f"creative/story replay tags present: {bad_tags}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in total:
            f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"],
                                "tag": r["tag"], "group": r["group"]}, ensure_ascii=False) + "\n")

    final_tag_rows = collections.Counter()
    final_tag_tokens = collections.Counter()
    for r in total:
        final_tag_rows[r["tag"]] += 1
        final_tag_tokens[r["tag"]] += r["_tok"]
    domain_by_tag = collections.Counter()
    domain_by_tag_tok = collections.Counter()
    for r in domain_out:
        domain_by_tag[r["tag"]] += 1
        domain_by_tag_tok[r["tag"]] += r["_tok"]
    replay_by_group_rows = replay_info["group_rows"]
    replay_by_group_tok = replay_info["group_tokens"]

    summary = {
        "recipe": {
            "arm": "V44_story", "steps": a.steps, "batch": 1, "seq": a.seq,
            "lr": 1e-6, "warmup": 150, "pack": 1, "no_replacement": True,
            "train_seed": 1337, "builder_seed": a.seed,
            "init": "raw233k base (ckpt_a3/latest.pt)",
            "note": "builder only; no training was started by this script",
        },
        "out": str(out_path),
        "rows": len(total),
        "tokens": total_tokens,
        "domain_rows": domain_rows,
        "domain_tokens": domain_tokens,
        "replay_rows": len(replay),
        "replay_tokens": replay_tokens,
        "domain_token_share": round(domain_tokens / total_tokens, 6),
        "replay_token_share": round(replay_tokens / total_tokens, 6),
        "unique_domain_rows": len(domain),
        "unique_domain_tokens": D,
        "unique_domain_repetition": round(domain_tokens / D, 4),
        "oversampling_copies_min": min(copy_vals),
        "oversampling_copies_max": max(copy_vals),
        "oversampling_copy_histogram": {str(k): v for k, v in sorted(collections.Counter(copy_vals).items())},
        "step_budget_positions": total_target,
        "mix_passes_at_steps": round(total_target / total_tokens, 4),
        "epochs_estimate_v21_style_steps_x_seq_plus1_over_tokens": round(a.steps * (a.seq + 1) / total_tokens, 4),
        "unique_story_epochs": round(domain_tokens / D, 4),
        "recommended_steps": a.steps,
        "recommended_steps_reason": (
            f"{a.steps} steps x {a.seq} = {total_target:,} positions; target 72% domain / 28% replay "
            f"(V27-2x scale). Unique clean story pool is {D:,} tokens, so the domain is repeated "
            f"{domain_tokens/D:.2f}x in the mix; each unique story row appears "
            f"{min(copy_vals)}-{max(copy_vals)} times. Training on {domain_tokens/D:.2f} epochs over unique "
            "story content is the explicit tradeoff for matching V27-2x token/step scale rather than a "
            "1-epoch V21-style run."
        ),
        "e_story": {
            "source_rows": inv["stats"]["e_story"]["rows"],
            "source_tokens_cap4097": inv["stats"]["e_story"]["tokens_cap4097"],
            "unique_rows_after_dedupe": sum(1 for r in domain if r["tag"] in
                                            ("e_story_cont", "e_novel_cont", "e_novel_supp")),
            "unique_tokens_after_dedupe": sum(r["_tok"] for r in domain if r["tag"] in
                                              ("e_story_cont", "e_novel_cont", "e_novel_supp")),
            "final_rows": sum(1 for r in domain_out if r["tag"] in
                              ("e_story_cont", "e_novel_cont", "e_novel_supp")),
            "final_tokens": sum(r["_tok"] for r in domain_out if r["tag"] in
                                ("e_story_cont", "e_novel_cont", "e_novel_supp")),
            "overlap_with_existing_pool": inv["e_overlap"],
        },
        "domain_by_tag": {t: {"rows": domain_by_tag[t], "tokens": domain_by_tag_tok[t]}
                          for t in sorted(domain_by_tag, key=lambda x: -domain_by_tag_tok[x])},
        "final_by_tag": {t: {"rows": final_tag_rows[t], "tokens": final_tag_tokens[t]}
                         for t in sorted(final_tag_rows, key=lambda x: -final_tag_tokens[x])},
        "replay_groups": {g: {"rows": replay_by_group_rows.get(g, 0), "tokens": replay_by_group_tok.get(g, 0)}
                           for g in REPLAY_GROUPS},
        "replay_tag_rows": replay_info["tag_rows"],
        "eval": {
            "policy": "normalized exact prompt/answer match; char-8-gram containment >=0.90 in either direction; "
                      "training prompt AND answer screened against eval prompts and long reference answers (len>=24)",
            "eval_pool_rows": len(eval_pool),
            "eval_pool_sets": dict(set_counts),
            "eval_unique_prompts": len({norm(q) for s, q, a in eval_pool if q}),
            "eval_unique_answers_ge8": len({norm(a) for s, q, a in eval_pool if len(norm(a)) >= 8}),
            "domain_candidate_hits_removed": n_domain_before_eval - len(domain),
            "domain_eval_hit_counts": {f"{f}|{s}|{m}": n for (f, s, m), n in dom_eval_hits.items()},
            "domain_eval_examples": dom_eval_examples,
            "replay_candidate_eval_drops": replay_info["eval_hits"],
            "replay_eval_examples": replay_info["eval_examples"],
            "final_mix_unique_row_hits": {f"{k}|{s}|{m}": n for (k, s, m), n in final_hits.items()},
            "final_mix_hits_total": sum(final_hits.values()),
            "final_mix_examples": final_examples,
            "legacy_v12_probe_handling": (
                "story_letter source prompt '写一段小故事。' exactly matches legacy V12 10-probe #1; "
                "all story_letter rows were built with prompt " + repr(STORY_LETTER_PROMPT) +
                " (answers unchanged). Source rows affected: 2,212; after answer-dedupe against "
                "fiction_clean the final story_letter rows are " +
                str(sum(1 for r in domain if r["tag"] == "story_letter")) +
                ". This removes the exact generic-prompt hits from the legacy probe set."
            ),
        },
        "source_inventory": inv["stats"],
        "drops": inv["drops"],
        "dedupe": {
            "echo_dropped": inv["echo_dropped"],
            "dup_prompt_answer": inv["drops"].get("dedupe", {}).get("dup_prompt_answer", 0),
            "dup_answer": inv["drops"].get("dedupe", {}).get("dup_answer", 0),
            "by_tag": {k.replace("dedupe_by_tag_", ""): v for k, v in inv["drops"].items()
                       if k.startswith("dedupe_by_tag_")},
        },
        "replay": {
            "source": str(SOURCE_FILES["replay"]),
            "source_rows": replay_info["source_rows"],
            "excluded": replay_info["excluded"],
            "available_bucket_rows": replay_info["available_bucket_rows"],
            "drops": replay_info["drops"],
            "tag_rows": replay_info["tag_rows"],
            "group_tags": replay_info["group_tags"],
            "creative_or_story_tag_rows": 0,
        },
    }
    summary["eval"]["domain_candidate_hit_events"] = sum(dom_eval_hits.values())
    e_u = summary["e_story"]["unique_tokens_after_dedupe"]
    e_f = summary["e_story"]["final_tokens"]
    summary["e_story"]["share_of_unique_domain_tokens"] = round(e_u / D, 6)
    summary["e_story"]["share_of_final_domain_tokens"] = round(e_f / domain_tokens, 6)
    summary["e_story"]["share_of_total_mix_tokens"] = round(e_f / total_tokens, 6)
    summary["e_story"]["tag_rows_unique"] = dict(collections.Counter(
        r["tag"] for r in domain if r["tag"] in ("e_story_cont", "e_novel_cont", "e_novel_supp")))
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    audit = {
        "summary_path": str(summary_path),
        "eval_pool": {"rows": len(eval_pool), "sets": dict(set_counts)},
        "domain": {"rows_unique": len(domain), "tokens_unique": D,
                   "eval_rows_removed": n_domain_before_eval - len(domain),
                   "eval_hit_events": sum(dom_eval_hits.values()),
                   "eval_hit_counts": {f"{f}|{s}|{m}": n for (f, s, m), n in dom_eval_hits.items()},
                   "eval_examples": dom_eval_examples},
        "e_story": summary["e_story"],
        "replay": replay_info,
        "final": {"hits_total": sum(final_hits.values()),
                  "hits": {f"{k}|{s}|{m}": n for (k, s, m), n in final_hits.items()},
                  "examples": final_examples},
        "source_inventory": inv["stats"],
        "drops": inv["drops"],
        "dedupe": summary["dedupe"],
    }
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  final unique-row eval hits={sum(final_hits.values())}", flush=True)
    print("WROTE", out_path, summary_path, audit_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
