#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build V44d: complete short stories + consistent character-name dropout.

Sources: V44 story mix, keeping only full, non-chunk, non-E, non-script story
rows (4,980 unique rows after prompt+answer dedupe).  Two name-remapped
variants are generated per story; no original-name copy is kept for rows that
contain a target name.  All occurrences of an original surname/alias/full name
are remapped consistently with a fresh surname pool, preserving alias chains
such as 老周/周叔/周医生 -> 老李/李叔/李医生.  Generic role words (老板/老师/
老太/老头/...) are deliberately not in the target-surname set.

Then sample V44 general replay to 28% of the final mix (the V44 replay block
already has zero story/creative and was eval-screened in the V44 audit).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import statistics
import sys

from tokenizers import Tokenizer

B = pathlib.Path("/root/autodl-tmp")
V44 = B / "sft_v20_extra/v44_story_mix.jsonl"
TOK = B / "tokenizer65k/tokenizer.json"
KEEP = {"story_letter", "creative_story", "fiction_short", "extra_story",
        "v7d_humor_story", "fiction_long", "v7d_story_long"}

# Surnames that occur in character names / aliases in the complete-story pool.
# Deliberately excludes generic role characters used by 老太/老头/老板/老师/...
SURNAMES = list("周陈赵孙郑吴李刘张魏马王韩钱秦白宋林何高罗梁徐黄杨朱胡郭谢唐许冯邓曹彭曾萧田董袁潘于蒋蔡余杜叶程苏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方邹孟熊邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万严覃武戴莫孔向汤")
SURNAME_SET = set(SURNAMES)
# Names that are not of the 老X/小X or S+role form, observed frequently in the pool.
FULL_NAMES = [
    "陈默", "陈屿", "林薇", "周明远", "林晚", "林晓", "林砚", "陈深",
    "周念", "周晴", "孙琴", "赵卫国", "孙小满", "陈半丁", "周建国", "周建军",
    "陈默", "林晚",
]
FULL_NAMES = sorted(set(FULL_NAMES), key=len, reverse=True)
ROLE_SUFFIX = "师傅|医生|老师|主任|警官|经理|老板|太太|先生|女士|姑娘|大哥|大姐|大爷|奶奶|叔|姨|婶|伯"


def clean(s: str) -> str:
    return (s.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
            .replace("\x0b", "\n").replace("\x0c", "\n")
            .replace("\x1c", "\n").replace("\x1d", "\n").replace("\x1e", "\n"))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def make_matcher():
    surnames = "".join(SURNAMES)
    full = "|".join(map(re.escape, FULL_NAMES))
    return re.compile(
        f"(?P<full>{full})"
        f"|老(?P<lao>[{surnames}])"
        f"|小(?P<xiao>[{surnames}])"
        f"|(?P<role_s>[{surnames}])(?P<role>{ROLE_SUFFIX})"
    )


MATCHER = make_matcher()


def remap_text(text: str, old_to_new: dict[str, str]) -> str:
    if not old_to_new:
        return text

    def repl(m: re.Match) -> str:
        if m.group("full"):
            name = m.group("full")
            return old_to_new.get(name[0], name[0]) + name[1:]
        if m.group("lao"):
            return "老" + old_to_new.get(m.group("lao"), m.group("lao"))
        if m.group("xiao"):
            return "小" + old_to_new.get(m.group("xiao"), m.group("xiao"))
        return old_to_new.get(m.group("role_s"), m.group("role_s")) + m.group("role")

    return MATCHER.sub(repl, text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-domain", default=str(B / "sft_v20_extra/v44d_complete_name_dropout_domain.jsonl"))
    ap.add_argument("--out-mix", default=str(B / "sft_v20_extra/v44d_mix.jsonl"))
    ap.add_argument("--summary", default=str(B / "sft_v20_extra/v44d_mix.summary.json"))
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--domain-share", type=float, default=0.72)
    ap.add_argument("--seed", type=int, default=20261230)
    a = ap.parse_args()
    tok = Tokenizer.from_file(str(TOK))
    rng = random.Random(a.seed)

    stories = []
    drops = collections.Counter()
    seen = set()
    with V44.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            tag = str(r.get("tag", ""))
            if tag.startswith("replay"):
                continue
            if tag not in KEEP:
                drops["tag_" + tag] += 1
                continue
            p = clean(str(r.get("prompt", "")))
            ans = clean(str(r.get("answer", "")))
            if not p.strip() or not ans.strip():
                drops["empty"] += 1
                continue
            k = (norm(p), norm(ans))
            if k in seen:
                drops["dup_prompt_answer"] += 1
                continue
            seen.add(k)
            nt = len(tok.encode(p).ids) + len(tok.encode(ans).ids) + 1
            if nt > 4096:
                drops["over_4096_tokens"] += 1
                continue
            if len(ans.strip()) < 150:
                drops["answer_lt150"] += 1
                continue
            stories.append({"tag": tag, "prompt": p, "answer": ans, "tokens": nt})
    print(f"[stories] unique complete={len(stories)} drops={dict(drops)}", flush=True)

    domain = []
    name_events = collections.Counter()
    changed_rows = 0
    no_name_rows = 0
    for i, r in enumerate(stories):
        p, ans = r["prompt"], r["answer"]
        # Find all target names in prompt+answer.
        found = list(MATCHER.finditer(p + "\n" + ans))
        old_surnames = set()
        for m in found:
            if m.group("full"):
                old_surnames.add(m.group("full")[0])
            elif m.group("lao"):
                old_surnames.add(m.group("lao"))
            elif m.group("xiao"):
                old_surnames.add(m.group("xiao"))
            else:
                old_surnames.add(m.group("role_s"))
        if not old_surnames:
            no_name_rows += 1
            domain.append({"prompt": p, "answer": ans, "tag": r["tag"],
                           "variant": 0, "name_dropout": False,
                           "source_tag": r["tag"], "tokens": r["tokens"],
                           "uid": hashlib.sha1((p + "\n" + ans).encode()).hexdigest()[:16]})
            continue
        changed_rows += 1
        for v in range(a.variants):
            local_rng = random.Random(a.seed + i * 101 + v * 1009)
            # Avoid surnames that appear as characters anywhere in the text.
            present_chars = set(p) | set(ans)
            pool = [s for s in SURNAMES if s not in old_surnames and s not in present_chars]
            if len(pool) < len(old_surnames):
                # Reuse from a wider list rather than leaving a name unmapped.
                pool = [s for s in SURNAMES if s not in old_surnames]
            local_rng.shuffle(pool)
            mapping = {old: new for old, new in zip(sorted(old_surnames), pool)}
            p2 = remap_text(p, mapping)
            a2 = remap_text(ans, mapping)
            for old, new in mapping.items():
                name_events[old] += 1
            domain.append({"prompt": p2, "answer": a2, "tag": "v44d_complete_name_dropout",
                           "source_tag": r["tag"], "variant": v, "name_dropout": True,
                           "tokens": len(tok.encode(p2).ids) + len(tok.encode(a2).ids) + 1,
                           "uid": hashlib.sha1((p2 + "\n" + a2).encode()).hexdigest()[:16]})
    # Extra safety: drop any over-4096 variant created by unusual name expansion (unlikely).
    domain = [r for r in domain if r["tokens"] <= 4096]
    total_domain_tokens = sum(r["tokens"] for r in domain)
    print(f"[domain] rows={len(domain)} tokens={total_domain_tokens/1e6:.2f}M changed_stories={changed_rows} no_name_stories={no_name_rows}", flush=True)
    print(f"[name] top remapped surnames={name_events.most_common(20)}", flush=True)

    # ---- replay: sample V44 replay rows down to target 28% ---------------------
    replay_all = []
    with V44.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if not str(r.get("tag", "")).startswith("replay"):
                continue
            p = clean(str(r.get("prompt", "")))
            ans = clean(str(r.get("answer", "")))
            nt = len(tok.encode(p).ids) + len(tok.encode(ans).ids) + 1
            replay_all.append({"prompt": p, "answer": ans, "tag": str(r.get("tag", "")), "tokens": nt})
    rng.shuffle(replay_all)
    replay_target = int(round(total_domain_tokens * (1 - a.domain_share) / a.domain_share))
    replay = []
    used = 0
    for r in replay_all:
        if used + r["tokens"] > replay_target:
            continue
        replay.append(r)
        used += r["tokens"]
        if used >= replay_target:
            break
    # ---- write domain + mix ----------------------------------------------------
    out_dom = pathlib.Path(a.out_domain)
    out_mix = pathlib.Path(a.out_mix)
    out_dom.parent.mkdir(parents=True, exist_ok=True)
    with out_dom.open("w", encoding="utf-8") as f:
        for r in domain:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with out_mix.open("w", encoding="utf-8") as f:
        for r in domain:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in replay:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total_tokens = total_domain_tokens + used
    # answer-token shares for the mix
    ans_share = collections.Counter()
    tot_ans = 0
    for r in domain:
        n = len(tok.encode(r["answer"]).ids)
        ans_share["domain"] += n
        tot_ans += n
    for r in replay:
        n = len(tok.encode(r["answer"]).ids)
        ans_share["replay"] += n
        tot_ans += n
    st = {
        "out_domain": str(out_dom), "out_mix": str(out_mix),
        "unique_complete_stories": len(stories), "domain_rows": len(domain),
        "domain_tokens": total_domain_tokens, "replay_rows": len(replay),
        "replay_tokens": used, "mix_tokens": total_tokens,
        "domain_share": round(total_domain_tokens / max(1, total_tokens), 4),
        "replay_share": round(used / max(1, total_tokens), 4),
        "answer_token_share": {k: round(v / max(1, tot_ans), 4) for k, v in ans_share.items()},
        "dropped_story_tags": dict(drops), "name_changed_stories": changed_rows,
        "no_name_stories": no_name_rows, "name_variants_per_story": a.variants,
        "name_remap_events_by_old_surname": dict(name_events.most_common()),
        "seed": a.seed, "steps_for_1_epoch_at_4097": round(total_tokens / 4097, 1),
    }
    pathlib.Path(a.summary).write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: st[k] for k in ("unique_complete_stories", "domain_rows", "domain_tokens",
                                          "replay_rows", "replay_tokens", "mix_tokens", "domain_share",
                                          "answer_token_share", "steps_for_1_epoch_at_4097")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
