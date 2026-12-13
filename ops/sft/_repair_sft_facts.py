# -*- coding: utf-8 -*-
"""SFT 事实修复：对被判错/存疑的行重新生成正确答案，并二次核查，目标残余 <1%。

用法（在 021 上，CPU 即可）：
  python3 ops/sft/_repair_sft_facts.py \
     --sft /root/autodl-tmp/sft/sft_v3_latest.jsonl \
     --clean /root/autodl-tmp/sft/sft_v3.factclean.jsonl \
     --out /root/autodl-tmp/sft/sft_v3.factfix.jsonl \
     --tags knowledge,know,wikidata,k12,domain --gen-workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
if not KEY:
    kp = pathlib.Path("/root/.ds_key")
    if kp.exists():
        KEY = kp.read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"

def call(sys_prompt: str, user: str, temp: float = 0.0) -> str:
    body = {"model": "deepseek-chat", "temperature": temp,
            "messages": [{"role": "system", "content": sys_prompt},
                         {"role": "user", "content": user}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"].strip()

GEN_SYS = ("你是严谨的百科作者。请针对问题给出**事实准确、简洁**的答案，直接给答案内容，"
           "不要复述问题、不要解释你的过程；如问题涉及敏感/违法内容，礼貌拒绝并说明原因。")
CHK_SYS = ("你是严格的事实审核员。判断答案中是否存在明显事实错误（数字错、概念错、与常识/专业事实冲突）。"
           "存在答 yes，否则答 no。只输出 yes 或 no。")

def gen(q: str) -> str:
    try:
        return call(GEN_SYS, f"问题：{q[:600]}\n请给出答案。").strip()
    except Exception:
        return ""

def check(q: str, a: str) -> bool:
    try:
        t = call(CHK_SYS, f"问题：{q[:400]}\n答案：{a[:900]}").lower()
        return not t.startswith("y")
    except Exception:
        return False

def keyof(d):
    return hashlib.sha1((str(d.get("prompt"))[:400] + "\x00" + str(d.get("answer"))[:600]).encode()).hexdigest()

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--clean", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", default="knowledge,know,wikidata,k12,domain")
    ap.add_argument("--gen-workers", type=int, default=8)
    ap.add_argument("--report", default="/root/_repair_report.json")
    a = ap.parse_args()

    tags = set(t.strip() for t in a.tags.split(",") if t.strip())
    clean_keys = set()
    for line in pathlib.Path(a.clean).read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            clean_keys.add(keyof(json.loads(line)))

    rows = [json.loads(l) for l in pathlib.Path(a.sft).read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    dropped = [d for d in rows if d.get("tag") in tags and keyof(d) not in clean_keys]
    print(f"总行 {len(rows)}，待修复(被判错) {len(dropped)}")

    def fix_one(d):
        q = str(d.get("prompt") or "")
        ans = gen(q)
        if not ans:
            return None
        if not check(q, ans):
            return None
        nd = dict(d)
        nd["answer"] = ans
        nd["repair"] = "synthetic_fix_v1"
        return nd

    fixed = []
    with ThreadPoolExecutor(max_workers=a.gen_workers) as ex:
        for nd in ex.map(fix_one, dropped):
            if nd:
                fixed.append(nd)
    print(f"修复成功 {len(fixed)} / {len(dropped)}")

    out = pathlib.Path(a.out)
    with out.open("w", encoding="utf-8") as f:
        for line in pathlib.Path(a.clean).read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                f.write(line + "\n")
        for d in fixed:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    rep = {"total": len(rows), "dropped": len(dropped), "fixed": len(fixed),
           "out": str(out), "rows_out": len(rows) - len(dropped) + len(fixed)}
    pathlib.Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("报告:", rep)
    return 0

if __name__ == "__main__":
    sys.exit(main())
