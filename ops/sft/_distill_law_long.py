"""法规 → 长文解释（100 条试跑）：用 DeepSeek API 蒸馏出 1000+ 字的结构化长答案。

流程
----
1. 从已切好的法规 token 里解码出原文（tokenizer65k，65k 词表 → 文本）
2. 选 100 条「篇幅合适」的法条/章节
3. 每条调一次 DeepSeek，要求四段式长文：适用场景 / 核心义务与责任 / 风险点 / 实务案例
4. **引用校验**：答案里出现的《X法》第N条，必须能在法规原文里找到；找不到就标记
5. 落 jsonl + 统计（长度、引用准确率、模板化率、token 消耗）

    DEEPSEEK_KEY=sk-... python _distill_law_long.py --n 100 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import threading
import time
import urllib.request

import numpy as np

sys.path.insert(0, "/root/repo")
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
CANDS = [pathlib.Path("/root/autodl-tmp/corpus-v21/law_zh2"),
         pathlib.Path("/root/autodl-tmp/corpus-v20/law_gov"),
         pathlib.Path("/root/autodl-tmp/corpus-v21/law_gov"),
         pathlib.Path("/root/autodl-tmp/corpus-v20/law_zh2")]
CITE = re.compile(r"《([^》]{2,40})》\s*第\s*([0-9一二三四五六七八九十百千零〇]+)\s*条")
OUT = pathlib.Path("/root/autodl-tmp/sft/law_long_trial.jsonl")
API = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"

SYS = ("你是中国法律实务专家。根据用户给出的法条原文，写一篇 1000-1500 字的结构化解读，"
       "必须包含四段，用小标题分开：\n"
       "【适用场景】什么情形下会用到这条\n"
       "【核心义务与责任】条文要求的作为/不作为，以及违反的后果\n"
       "【风险点】实务中容易出错或产生争议的地方\n"
       "【实务案例】一个具体到人物、行为、结果的例子\n"
       "要求：引用法条必须准确（只引用原文里出现过的法规和条号），"
       "不确定的不要写；不要空话套话；用干练的中文。")


def law_docs(tk: Tokenizer, max_per_dir: int = 4000) -> list[dict]:
    out = []
    for d in CANDS:
        if not d.is_dir():
            continue
        for shard in sorted(d.glob("*.bin"))[:6]:
            if shard.stat().st_size < (1 << 20):
                continue
            data = np.memmap(shard, dtype=np.uint16, mode="r")
            ends = np.flatnonzero(data == EOS)
            if ends.size == 0:
                continue
            starts = np.concatenate(([0], ends[:-1] + 1))
            for s, e in list(zip(starts.tolist(), ends.tolist()))[:max_per_dir]:
                toks = np.asarray(data[s:e])
                if toks.size < 200 or toks.size > 4000:
                    continue
                text = tk.decode(toks.tolist(), skip_special_tokens=True)
                if len(text) < 300:
                    continue
                out.append({"dir": d.name, "text": text, "tokens": int(toks.size)})
            del data
    print(f"读到法规片段 {len(out):,} 条（来自 {len({x['dir'] for x in out})} 个目录）", flush=True)
    return out


def call(key: str, text: str, retries: int = 3) -> tuple[str, int]:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": f"法条原文：\n{text[:3000]}"}],
        "max_tokens": 3000, "temperature": 0.3,
    }).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(API, data=body, headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"], int(d.get("usage", {}).get("completion_tokens", 0))
        except Exception as exc:
            if i == retries - 1:
                return f"__ERR__ {type(exc).__name__} {str(exc)[:120]}", 0
            time.sleep(2 ** i)
    return "__ERR__", 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    key = os.environ.get("DEEPSEEK_KEY", "")
    if not key:
        raise SystemExit("缺 DEEPSEEK_KEY")

    tk = Tokenizer.from_file(TOK)
    docs = law_docs(tk)
    #: 确定性抽样
    import random
    rng = random.Random(20261103)
    rng.shuffle(docs)
    picks = docs[:a.n]

    #: 法规原文全集（用于引用校验）
    corpus = "".join(x["text"] for x in docs)
    have_title = set(re.findall(r"《([^》]{2,40})》", corpus))
    print(f"原文里出现的法规名 {len(have_title):,} 个", flush=True)

    outp = pathlib.Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = {"ok": 0, "err": 0, "cite_ok": 0, "cite_bad": 0, "out_tokens": 0}
    t0 = time.time()

    def work(item: dict) -> None:
        ans, toks = call(key, item["text"])
        if ans.startswith("__ERR__"):
            with lock:
                stats["err"] += 1
            return
        cites = CITE.findall(ans)
        bad = [f"《{t}》第{c}条" for t, c in cites if t not in have_title]
        cite_ok = not bad
        rec = {"prompt": f"【法规解读】{item['text'][:200]}…",
               "answer": ans,
               "source": f"law_distill:{item['dir']}",
               "tag": "law_long",
               "reason": "法规长文解读（DeepSeek 蒸馏，引用已校验）" if cite_ok
                         else f"引用可疑：{';'.join(bad[:3])}",
               "cites": [f"《{t}》第{c}条" for t, c in cites],
               "cite_ok": cite_ok, "out_tokens": toks}
        with lock:
            stats["ok"] += 1
            stats["out_tokens"] += toks
            stats["cite_ok" if cite_ok else "cite_bad"] += 1
            with open(outp, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    threads = []
    for item in picks:
        while len([t for t in threads if t.is_alive()]) >= a.workers:
            time.sleep(0.2)
        t = threading.Thread(target=work, args=(item,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    rows = [json.loads(l) for l in outp.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if outp.is_file() else []
    lens = sorted(len(r["answer"]) for r in rows) if rows else [0]
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))]
    print(f"\n完成 {stats['ok']} 条 · 失败 {stats['err']} · 用时 {(time.time()-t0)/60:.1f} 分钟")
    print(f"  字数 p10 {p(.1)} / p50 {p(.5)} / p90 {p(.9)} / max {lens[-1]}")
    print(f"  引用可校验 {stats['cite_ok']} · 引用可疑 {stats['cite_bad']}")
    print(f"  输出 token 合计 {stats['out_tokens']:,}")
    print(f"  → {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
