#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V31 knowledge/facts arm data builder (runs on 002 where the sources live).

Sources (all on 002):
  * hf_extra/api_extra.jsonl            60k general Q&A (finance/psych/...)
  * data/buckets_final4/sft_kb_facts.jsonl   29.8k Wikidata short facts (mostly)
  * data/buckets_final4/sft_kb_baike.jsonl   13.3k encyclopedic Q&A (noisy; filtered)
  * hf_extra/bio_extra.jsonl + biology_api.jsonl
  * SFT-10.2 mix rows: tag e_knowledge / e_llm_knowledge, src_tag short_know / know
    plus subject buckets e_chemistry / e_biology / e_astronomy / e_art /
    e_chinese_lit / e_civil_exam.

Every row is written as a gated JSONL record:
    {"prompt": ..., "answer": ..., "tag": "knowledge_v31", "skill": <source>}

Cleaning rules:
  * strip the legacy "问：… 答：" wrapper from both prompt and answer (eval uses
    the "问：{q}\\n答：" wrapper at inference, so training prompts stay bare);
  * drop refusals / placeholders / NSFW / personal-advice answers;
  * drop prompts that are too long (>300 chars) or too short;
  * prompt-level exact dedupe across all sources;
  * exact + near (8-gram) screen against every eval prompt (610-v2 incl.
    general140, probes_v26, expert_suite_v23).

Usage (on 002):
    python ops/sft/_build_v31_knowledge_data.py \
        --out-dir /root/autodl-tmp/quality_new_experts/knowledge_v31
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

QNE = pathlib.Path("/root/autodl-tmp/quality_new_experts")
HF = pathlib.Path("/root/autodl-tmp/hf_extra")
BUCKETS = pathlib.Path("/root/autodl-tmp/data/buckets_final4")
SFT102 = pathlib.Path("/root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl")
REPO = pathlib.Path("/root/repo")
TAG = "knowledge_v31"

WS = re.compile(r"\s+")
NON_WORD = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")

BAD_ANS = re.compile(
    r"(你未提供|未提供具体|请(你)?补充|无法确定|查不到|无法判断|作为(一个)?(AI|人工智能)|"
    r"以上(内容|回答|建议).{0,8}(仅供参考|不构成)|建议(您|你).{0,8}(咨询|就医)|"
    r"如有(疑问|不适).{0,12}(咨询|就医)|不构成(任何)?(法律|医疗|投资)建议|抱歉|对不起)"
)
NSFW = re.compile(
    r"(性交|做爱|阴茎|阴道|避孕|怀孕|流产|男朋友|女朋友|性生活|阳痿|早泄|妇科|男科|"
    r"自慰|乳头|乳房|阴部|精液|月经|出轨|接吻|同性恋)"
)
#: post-audit filters: non-knowledge task prompts in sft_short_know and medical-advice questions
TASK = re.compile(r"(改写|润色|翻译成|译成|写成|生成|起个?名|取个?名|祝福语|文案|广告语|故事|对联|歌词|剧本|口号|面试|简历|邮件)")
ADVICE = re.compile(r"(吃什么药|抹什么药|用什么药|怎么治|哪家医院|挂什么科|怎么办才好|偏方)")

EVAL_FILES = [
    "docs/bench/expert_probes_v26/all.jsonl",
    "docs/bench/expert_suite_v23.jsonl",
    "docs/bench/general140_v24.jsonl",
    "docs/bench/bench300-v3-1123.json",
    "dist/20261122/bench/tool_125.json",
    "dist/20261122/bench/supp_200.json",
]

# tags / src_tags from the SFT-10.2 mix used as knowledge domain
SFT_TAGS = {
    "e_knowledge": "sft_knowledge",
    "e_llm_knowledge": "sft_llm_knowledge",
    "e_chemistry": "subject_chemistry",
    "e_biology": "subject_biology",
    "e_astronomy": "subject_astronomy",
    "e_art": "subject_art",
    "e_chinese_lit": "subject_chinese_lit",
    "e_civil_exam": "subject_civil_exam",
}
SFT_SRC_TAGS = {"short_know": "sft_short_know", "know": "sft_know"}


def norm(s: str) -> str:
    return NON_WORD.sub("", str(s or "").lower())


def shingles(n: str, k: int = 8) -> set[str]:
    return {n[i:i + k] for i in range(max(0, len(n) - k + 1))}


def clean_prompt(p: str) -> str:
    p = WS.sub(" ", str(p or "")).strip()
    p = re.sub(r"^问[：:]\s*", "", p)
    p = re.sub(r"\s*答[：:]\s*$", "", p)
    return p.strip()


def clean_answer(a: str) -> str:
    a = str(a or "").replace("\r", " ").replace("\n", " ")
    a = WS.sub(" ", a).strip()
    a = re.sub(r"^答[：:]\s*", "", a)
    a = re.sub(r"^问[：:].*?答[：:]\s*", "", a)
    return a.strip()


def bad_answer(a: str, min_len: int = 1) -> bool:
    if len(a) < min_len:
        return True
    if BAD_ANS.search(a) or NSFW.search(a):
        return True
    return False


class EvalScreen:
    def __init__(self, prompts: list[str], near: float = 0.9):
        self.near = near
        self.exact: set[str] = set()
        self.norm: list[str] = []
        self.sets: list[set[str]] = []
        self.index: dict[str, list[int]] = collections.defaultdict(list)
        for q in prompts:
            n = norm(clean_prompt(q))
            if not n or n in self.exact:
                continue
            self.exact.add(n)
            sh = shingles(n)
            idx = len(self.norm)
            self.norm.append(n)
            self.sets.append(sh)
            if len(sh) >= 4:
                for g in sh:
                    self.index[g].append(idx)

    def check(self, prompt: str) -> bool:
        n = norm(clean_prompt(prompt))
        if not n:
            return True
        if n in self.exact:
            return True
        sh = shingles(n)
        if len(sh) < 4:
            return False
        cand: set[int] = set()
        for g in sh:
            cand.update(self.index.get(g, ()))
        for i in cand:
            es = self.sets[i]
            inter = len(sh & es)
            if inter and (inter / len(sh) >= self.near or inter / len(es) >= self.near):
                return True
        return False


def load_eval_questions(repo: pathlib.Path) -> list[str]:
    out: list[str] = []
    for rel in EVAL_FILES:
        p = repo / rel
        if not p.is_file():
            alt = repo / "docs/_archive-610-20261123" / rel
            if alt.is_file():
                p = alt
            else:
                continue
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("q") or r.get("prompt") or r.get("question") or ""
                if q:
                    out.append(str(q))
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("items") or data.get("data") or data.get("questions") or []
            for r in data:
                if isinstance(r, dict):
                    q = r.get("q") or r.get("prompt") or r.get("question") or ""
                    if q:
                        out.append(str(q))
    return out


class Collector:
    def __init__(self, screen: EvalScreen):
        self.screen = screen
        self.rows: list[dict] = []
        self.seen: set[str] = set()
        self.stats: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self.by_skill: dict[str, list[dict]] = collections.defaultdict(list)

    def add(self, skill: str, prompt: str, answer: str, min_len: int = 1, source: str = "") -> None:
        st = self.stats[skill]
        st["raw"] += 1
        p = clean_prompt(prompt)
        a = clean_answer(answer)
        if len(p) < 3 or len(p) > 300 or "\ufffd" in p or "\ufffd" in a:
            st["bad_prompt"] += 1
            return
        if bad_answer(a, min_len):
            st["bad_answer"] += 1
            return
        if self.screen.check(p):
            st["leak"] += 1
            return
        n = norm(p)
        if n in self.seen:
            st["dup"] += 1
            return
        self.seen.add(n)
        rec = {"prompt": p, "answer": a, "tag": TAG, "skill": skill}
        if source:
            rec["source"] = source
        self.rows.append(rec)
        self.by_skill[skill].append(rec)
        st["kept"] += 1


def _iter_jsonl(path: pathlib.Path):
    if not path.is_file():
        raise SystemExit(f"missing source: {path}")
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(QNE / "knowledge_v31"))
    ap.add_argument("--repo", default=str(REPO))
    a = ap.parse_args()
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    screen = EvalScreen(load_eval_questions(pathlib.Path(a.repo)))
    col = Collector(screen)

    # 1) Wikidata short facts (short answers: 1-2 chars allowed)
    for r in _iter_jsonl(BUCKETS / "sft_kb_facts.jsonl"):
        col.add("kb_facts", r.get("prompt", ""), r.get("answer", ""), min_len=1,
                source=str(r.get("source", "")))

    # 2) general Q&A (api_extra): 60k concise answers
    for r in _iter_jsonl(HF / "api_extra.jsonl"):
        col.add("kb_api", r.get("prompt", ""), r.get("answer", ""), min_len=4)

    # 3) biology
    for r in _iter_jsonl(HF / "bio_extra.jsonl"):
        col.add("kb_bio", r.get("prompt", ""), r.get("answer", ""), min_len=4)
    for r in _iter_jsonl(HF / "biology_api.jsonl"):
        col.add("kb_bio", r.get("prompt", ""), r.get("answer", ""), min_len=4)

    # 4) SFT-10.2 knowledge / subject rows
    for r in _iter_jsonl(SFT102):
        tag = str(r.get("tag", ""))
        src_tag = str(r.get("src_tag", ""))
        if tag in SFT_TAGS:
            skill = SFT_TAGS[tag]
            p = r.get("prompt", "")
            if skill == "subject_civil_exam" and str(p).startswith("面试结构化"):
                continue
            col.add(skill, p, r.get("answer", ""), min_len=4, source="sft10_2:" + tag)
        elif src_tag in SFT_SRC_TAGS:
            skill = SFT_SRC_TAGS[src_tag]
            p = str(r.get("prompt", ""))
            if skill == "sft_short_know" and (TASK.search(p) or ADVICE.search(p)):
                continue
            col.add(skill, p, r.get("answer", ""), min_len=4, source="sft10_2:" + src_tag)

    # 5) kb_baike (Baidu-Zhidao style) is intentionally NOT used: the 2026-12-28
    # audit found mostly medical-advertising / stock-tip / relationship advice
    # with shaky facts (see docs/bench/v31-data-audit-20261228.md).  The gated
    # file on 002 is kept for reference only.

    # write per-skill files (the mix builder registers each file as a domain source)
    files: dict[str, dict] = {}
    for skill, rows in sorted(col.by_skill.items()):
        fp = out_dir / f"{skill}.gated.jsonl"
        with fp.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        chars = sum(len(r["prompt"]) + len(r["answer"]) for r in rows)
        files[skill] = {"file": fp.name, "rows": len(rows), "chars": chars,
                        "est_tokens": round(chars / 1.6)}
        print(f"[{skill:20s}] rows={len(rows):6d} chars={chars/1e6:6.2f}M est_tokens~{chars/1.6/1e6:.2f}M", flush=True)

    total_rows = sum(v["rows"] for v in files.values())
    total_tokens = sum(v["est_tokens"] for v in files.values())
    summary = {
        "tag": TAG,
        "rows": total_rows,
        "est_tokens_chars_over_1.6": total_tokens,
        "files": files,
        "stats": {k: dict(v) for k, v in sorted(col.stats.items())},
        "eval_screen": {"files": EVAL_FILES, "near": 0.9},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TOTAL rows={total_rows} est_tokens~{total_tokens/1e6:.2f}M -> {out_dir}")
    print(json.dumps({k: dict(v) for k, v in sorted(col.stats.items())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
