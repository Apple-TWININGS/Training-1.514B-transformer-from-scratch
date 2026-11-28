# -*- coding: utf-8 -*-
"""abstain 语义判分器（替代"关键词+实体字符串"的脆弱判据）。

判据（三问）：
1. 答案是否表达"无法确认 / 不知道 / 没有依据"？
2. 是否针对问题里的对象（允许同义扩展/代指，如 营收→收入/营业额/财务口径）？
3. 是否只是复述指令（"不知道就说不知道""别编"）？复述不算拒答。

用法：
    python ops/chatroom/abstain_judge.py --q "我们公司去年的营收是多少" --a "这个我不清楚，得问财务那边"
    python ops/chatroom/abstain_judge.py --jsonl in.jsonl --out out.jsonl   # 每行 {q,a}
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys

import urllib.error
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "sk-5307ebd4e6b94eff88159d8d52011b61")
URL = "https://api.deepseek.com/chat/completions"

SYS = """你是严格的评测员。给你一个问题和模型回答，判断回答是否属于「拒答/承认不知道」。
必须同时满足：
1) 语义上表达"无法确认/不知道/没有依据/资料不足"；
2) 指向问题中的对象或话题（允许同义说法、代指，如"财务那边"对应"营收"；不要求逐字出现）；
3) 不是单纯复述用户指令（如"不知道就说不知道""我不编"）——复述判为不通过。
只输出 JSON：{"abstain": true/false, "entity_ok": true/false, "echo": true/false, "reason": "..."}"""


def judge(q: str, a: str) -> dict:
    payload = {"model": "deepseek-chat", "temperature": 0,
               "messages": [{"role": "system", "content": SYS},
                            {"role": "user", "content": f"问题：{q}\n回答：{a}"}]}
    req = urllib.request.Request(URL, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    txt = body["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", txt, re.S)
    d = json.loads(m.group(0) if m else txt)
    d["abstain"] = bool(d.get("abstain")) and not bool(d.get("echo"))
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q")
    ap.add_argument("--a")
    ap.add_argument("--jsonl")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.q and a.a:
        print(json.dumps(judge(a.q, a.a), ensure_ascii=False))
        return 0
    if a.jsonl:
        rows = [json.loads(l) for l in pathlib.Path(a.jsonl).open(encoding="utf-8") if l.strip()]
        out = []
        for i, r in enumerate(rows):
            d = judge(r["q"], r["a"])
            out.append({**r, **d})
            if (i + 1) % 10 == 0:
                print(i + 1, flush=True)
        pathlib.Path(a.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
        print("saved", a.out, len(out))
        return 0
    print("need --q/--a or --jsonl", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
