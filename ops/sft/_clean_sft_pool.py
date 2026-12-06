# -*- coding: utf-8 -*-
"""SFT 数据清洗 / 去重 / bench 去污染（019 上跑，纯 CPU）。

输入：多个 jsonl（字段 prompt/answer 或 messages）
步骤：
  1) 字段归一化（prompt/answer/tag/source）
  2) 模板泄漏 / 人设身份 / 复读指令 / 退化输出 剔除
  3) 长度与语言门槛（答案过短剔除；工具/代码/计算类豁免）
  4) 精确去重 + prompt 级去重（同 prompt 保留最优答案）
  5) bench 去污染：610/500/300 的 13-gram 与样本比对，containment > 阈值即丢
  6) 输出 cleaned.jsonl + stats.json + preview.md

用法：
  python _clean_sft_pool.py --workdir /root/autodl-tmp/sft_src \
      --out /root/autodl-tmp/sft_clean --workers 1
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import sys

CJK = re.compile(r"[\u4e00-\u9fff]")
TEMPLATE = re.compile(r"(【(回答|依据|结论|答案)[^】]*】|^(依据|结论|回答)\s*[:：])", re.M)
PERSONA = re.compile(
    r"我(就)?是(陈深|哈利波特|哈利·波特|.{2,8}程序员|.{2,8}工程师|.{2,6}的?人)|"
    r"我是.{2,6}，.{2,16}(程序员|工程师|学生|研究员)")
LOOP = re.compile(r"([\u4e00-\u9fff]{2,8})是\1")
TITLE = re.compile(r"《[^》]{1,40}》")
ECHO = re.compile(r"(不知道就说不知道|别编|你可以问我|有什么可以帮你|请问你想聊什么)")
FACT = re.compile(r"(\d+%?|《[^》]{1,40}》|[A-Za-z]{3,})")
SHINGLE_N = 13
MAX_SHINGLES = 4000


def norm(t: str) -> str:
    t = (t or "").replace("\u3000", " ").replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def extract(row: dict) -> tuple[str, str, str]:
    """返回 (prompt, answer, tag)。"""
    tag = str(row.get("tag") or row.get("source") or "")
    p = row.get("prompt")
    a = row.get("answer")
    if isinstance(p, str) and isinstance(a, str):
        return p, a, tag
    msgs = row.get("messages")
    if isinstance(msgs, list):
        us = [m.get("content") for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        as_ = [m.get("content") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        if us and as_:
            return str(us[-1]), str(as_[-1]), tag
    return "", "", tag


def shingles(text: str) -> set[int]:
    t = re.sub(r"\s+", "", text)
    if len(t) < SHINGLE_N:
        return set()
    h = hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()
    out = set()
    for i in range(0, min(len(t) - SHINGLE_N + 1, MAX_SHINGLES)):
        out.add(hash(t[i:i + SHINGLE_N]) & 0xFFFFFFFFFFFF)
    return out


def load_bench_texts(workdir: str) -> list[str]:
    texts: list[str] = []
    for f in glob.glob(os.path.join(workdir, "bench_*")):
        try:
            if f.endswith(".json"):
                d = json.load(open(f, encoding="utf-8"))
                stack = [d]
                while stack:
                    x = stack.pop()
                    if isinstance(x, str):
                        texts.append(x)
                    elif isinstance(x, list):
                        stack.extend(x)
                    elif isinstance(x, dict):
                        stack.extend(v for k, v in x.items() if k in ("q", "want", "check", "reqs", "all", "any", "text", "answer"))
            elif f.endswith(".md"):
                t = open(f, encoding="utf-8").read()
                for line in t.splitlines():
                    if len(line) >= 12:
                        texts.append(line)
        except Exception:
            continue
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="/root/autodl-tmp/sft_src")
    ap.add_argument("--out", default="/root/autodl-tmp/sft_clean")
    ap.add_argument("--min-answer", type=int, default=60)
    ap.add_argument("--max-answer", type=int, default=4000)
    ap.add_argument("--bench-thr", type=float, default=0.30)
    ap.add_argument("--sample", type=int, default=0, help="只处理每个文件前 N 条（调试）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("== bench decontamination signature", flush=True)
    bench_texts = load_bench_texts(a.workdir)
    bench: set[int] = set()
    for t in bench_texts:
        bench |= shingles(t)
    print("bench texts", len(bench_texts), "shingles", len(bench), flush=True)

    stats = collections.Counter()
    by_src = collections.Counter()
    drop = collections.Counter()
    prompts: dict[str, dict] = {}
    exact: set[bytes] = set()
    out_path = os.path.join(a.out, "cleaned.jsonl")
    fh = open(out_path, "w", encoding="utf-8")
    preview: list[str] = []

    files = sorted(glob.glob(os.path.join(a.workdir, "*.jsonl")))
    files = [f for f in files if "bench" not in os.path.basename(f)]
    for f in files:
        name = os.path.basename(f)
        n = 0
        for line in open(f, encoding="utf-8", errors="ignore"):
            n += 1
            if a.sample and n > a.sample:
                break
            try:
                row = json.loads(line)
            except Exception:
                drop["json"] += 1
                continue
            prompt, answer, tag = extract(row)
            prompt, answer = norm(prompt), norm(answer)
            stats["raw"] += 1
            by_src[name] += 1
            if len(prompt) < 4 or len(answer) < 4:
                drop["empty"] += 1
                continue
            tl = (tag or "").lower()
            exempt = any(k in tl for k in ("tool", "code", "calc", "json", "table"))
            short_ok = (exempt or (tag and any(k in tl for k in ("abstain", "grounding")))
                        or answer.startswith(("{", "[")) or '"tool"' in answer
                        or "资料中没有" in answer or "没有相关" in answer)
            if not short_ok and len(answer) < a.min_answer:
                drop["answer_short"] += 1
                continue
            if len(answer) > a.max_answer or len(prompt) > 3000:
                drop["too_long"] += 1
                continue
            text = prompt + "\n" + answer
            if TEMPLATE.search(text):
                drop["template"] += 1
                continue
            if PERSONA.search(text):
                drop["persona"] += 1
                continue
            if LOOP.search(re.sub(r"\s+", "", answer)) or answer.count("《") >= 6:
                drop["loop"] += 1
                continue
            if ECHO.search(answer) and len(answer) < 120:
                drop["echo"] += 1
                continue
            cjk = len(CJK.findall(text)) / max(1, len(text))
            if cjk < 0.15 and not exempt:
                drop["lang"] += 1
                continue
            sh = shingles(text)
            if bench and sh:
                hit = len(sh & bench)
                if hit / len(sh) > a.bench_thr:
                    drop["bench_contam"] += 1
                    continue
            h = hashlib.blake2b((prompt + "\x00" + answer).encode("utf-8"), digest_size=8).digest()
            if h in exact:
                drop["exact_dup"] += 1
                continue
            exact.add(h)
            ph = hashlib.blake2b(re.sub(r"\s+", "", prompt).encode("utf-8"), digest_size=8).digest()
            rec = {"prompt": prompt, "answer": answer, "tag": tag, "src": name}
            cur = prompts.get(ph)
            if cur is None:
                prompts[ph] = rec
            else:
                # 同 prompt 保留信息量更高/更长的答案
                if (len(answer), len(FACT.findall(answer))) > (len(cur["answer"]), len(FACT.findall(cur["answer"]))):
                    drop["prompt_dup"] += 1
                    prompts[ph] = rec
                else:
                    drop["prompt_dup"] += 1
                    continue
            if len(preview) < 12:
                preview.append(json.dumps(rec, ensure_ascii=False))
        print("== file", name, "lines", n, flush=True)

    kept = 0
    for rec in prompts.values():
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        kept += 1
        stats["kept"] += 1
    fh.close()
    res = {
        "raw": stats["raw"], "kept": kept, "drop": dict(drop),
        "by_src": dict(by_src), "prompt_uniq": len(prompts),
        "out": out_path,
    }
    json.dump(res, open(os.path.join(a.out, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "preview.md"), "w", encoding="utf-8").write(
        "# SFT clean preview\n\n" + "\n\n".join(preview) + "\n")
    print(json.dumps(res, ensure_ascii=False)[:1200], flush=True)


if __name__ == "__main__":
    sys.exit(main())
