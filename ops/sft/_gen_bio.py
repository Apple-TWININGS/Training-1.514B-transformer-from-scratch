# -*- coding: utf-8 -*-
"""Generate extra encyclopedic / knowledge / philosophy / psychology / history / geography /
science / common-sense / fund-stock Q&A via DeepSeek API, deduped against existing API gen sets."""
from __future__ import annotations
import os

import concurrent.futures as cf
import hashlib
import json
import pathlib
import random
import re
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
EXISTING = pathlib.Path(r"E:\backup_api_gen")
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\api_extra_bio")
RND = random.Random(20261208)

SYS = ("你是严谨的百科编辑。只写确定正确、无争议、无时效性风险的事实；股票基金类只讲概念、"
       "机制和风险，不给投资建议。不编造，不重复。")


def call(user, temp=0.8, mt=3500, retries=3):
    body = json.dumps({"model": "deepseek-chat", "temperature": temp, "max_tokens": mt,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": user}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:
            import time
            time.sleep(4 * (i + 1))
    return ""


def parse_list(text):
    text = re.sub(r"^```(json)?", "", (text or "").strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


TOPICS = {
    "生物": ["细胞", "遗传与基因", "进化", "免疫", "神经系统", "内分泌", "生态", "微生物", "植物", "动物"],
    "医学": ["常见病", "疫苗", "用药常识", "急救", "体检指标", "营养", "睡眠", "心理健康"],
    "健康": ["运动", "饮食", "减脂", "慢性病预防", "儿童健康", "老年健康", "公共卫生"],
}


def gen_batch(cat, topic, n=14):
    user = (f"围绕「{cat}·{topic}」写 {n} 组中文问答对。问题要具体、不重复；答案 30–80 字，"
            f"准确、直接，不吹不黑。{'只讲概念机制，不给投资建议。' if cat == '基金股票' else ''}"
            '只输出 JSON 数组：[{"q":"...","a":"..."}]')
    return [(p.get("q", "").strip(), p.get("a", "").strip()) for p in parse_list(call(user)) if p.get("q") and p.get("a")]


def norm(s):
    return re.sub(r"[\s，。？！、：；\"'（）()【】\[\]《》<>·,.?!:;]+", "", s or "").lower()


def load_existing():
    seen = set()
    for p in EXISTING.glob("*.jsonl"):
        try:
            with open(p, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    q = d.get("prompt") or d.get("question") or ""
                    if q:
                        seen.add(norm(str(q)))
        except Exception:
            pass
    prev = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\sft_extra\sft_extra_v2.jsonl")
    if prev.exists():
        for line in open(prev, encoding="utf-8"):
            d = json.loads(line)
            seen.add(norm(d.get("prompt", "")))
    return seen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = load_existing()
    print("existing prompts", len(seen), flush=True)
    target = int(__import__("os").environ.get("TARGET_ROWS", "5000"))
    rows, batches = [], 0
    pairs = [(cat, topic) for cat, topics in TOPICS.items() for topic in topics]
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        pending = set()
        while len(rows) < target:
            while len(pending) < 16:
                cat, topic = RND.choice(pairs)
                pending.add(ex.submit(gen_batch, cat, topic))
            done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in done:
                batches += 1
                try:
                    got = f.result()
                except Exception:
                    got = []
                for q, a in got:
                    nq = norm(q)
                    if not nq or nq in seen:
                        continue
                    if not (10 <= len(a) <= 260):
                        continue
                    seen.add(nq)
                    rows.append({"prompt": q, "answer": a, "tag": "api_extra"})
                if batches % 50 == 0:
                    print("batches", batches, "rows", len(rows), flush=True)
    out = OUT / "api_extra.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("TOTAL", len(rows), "->", out, flush=True)


if __name__ == "__main__":
    main()
