# -*- coding: utf-8 -*-
"""逐条修复 SFT 中判错的事实问答（替换答案，不删除行；2026-12-16）

输入：原始 mix + 事实核查缓存（cache 值 == "no" 的短事实行）；
输出：每条的新答案映射（key -> new_answer），供重建语料时替换。
流程：批量重写 → 事实/法律核查 → 不合格重写一次 → 再核查；保留所有行。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = (ROOT / ".cache/_ds_key.txt").read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
PUNCT = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()《》【】\[\]…\-—·]+")
TAGS = {"short_know", "know", "knowledge", "k12", "domain_oss", "domain_policy", "law_qa", "biz"}


def q_of(p: str) -> str:
    t = str(p or "")
    if t.startswith("问："):
        t = t[2:]
    if "\n答：" in t:
        t = t.split("\n答：", 1)[0]
    return t.strip()


def fkey(d: dict) -> str:
    return hashlib.sha1((str(d["prompt"])[:400] + "\x00" + str(d["answer"])[:600]).encode()).hexdigest()


def call(messages, max_tokens=1000, temp=0.2, retries=3) -> str:
    body = {"model": "deepseek-chat", "temperature": temp, "max_tokens": max_tokens, "messages": messages}
    for a in range(retries):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {KEY}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read().decode())["choices"][0]["message"]["content"]
        except Exception as ex:
            if a == retries - 1:
                raise
            time.sleep(1 + a * 2)
    return ""


def parse_json_array(txt: str, n: int):
    m = re.search(r"\[.*\]", txt, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return None
    if isinstance(arr, list) and len(arr) == n and all(isinstance(x, str) and x.strip() for x in arr):
        return [x.strip() for x in arr]
    return None


SYS_LEGAL = ("你是严谨的中国法律问答编辑。任务：修复 SFT 训练数据中的法律问答。"
             "要求：\n1) 直接回答问题；题目给出相关法条/案情时优先依据题目作答；\n"
             "2) 可引用法条，但只能引用确定真实存在的法律名称与条号；不确定条号时只写法律名称或概括规则，绝不编造；\n"
             "3) 不编造案情、当事人、数字、期限；不答非所问，不只反问或只让用户咨询律师；\n"
             "4) 中文，30–250 字，条理清楚；\n5) 只输出答案正文，不要‘答：’等前缀。")
SYS_GEN = ("你是严谨的事实问答编辑。下面是 SFT 训练数据中一条被判有事实错误或答非所问的问答。"
           "请根据题目重写一个准确、直接回答问题的答案，30–200 字，不编造数字/法条/人名；"
           "如果题目信息不足，就给出保守但直接的回答。只输出答案正文，不要‘答：’等前缀。")
JUDGE_LEGAL = ("你是严谨的中国法律事实核查员。对每条「题目+改写答案」判断：答案是否事实/法律正确"
               "（法条名称、条号、结论无编造或明显错误；与题目给定法条一致）；是否直接回答了问题"
               "（没有答非所问、没有只反问/只让咨询律师）；是否编造案情或数字。"
               "只输出 JSON 数组，元素为 yes 或 no，不要解释。")
JUDGE_GEN = ("你是严格的事实核查员。对每个「问题+答案」判断答案是否事实正确且回答了问题。"
             "只输出 JSON 数组，元素为 yes 或 no，不要解释。")


def parse_yesno(txt: str, n: int):
    m = re.search(r"\[.*\]", txt, re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list) and len(arr) == n:
                return ["yes" if str(v).lower().startswith("y") else
                        ("no" if str(v).lower().startswith("n") else "unknown") for v in arr]
        except Exception:
            pass
    toks = re.findall(r"\b(yes|no)\b|(是|否|正确|错误)", txt.lower())
    vals = []
    for a, b in toks:
        v = a or b
        if v in ("yes", "是", "正确"):
            vals.append("yes")
        elif v in ("no", "否", "错误"):
            vals.append("no")
    return vals if len(vals) == n else []


def gen_batch(items, strict=False):
    """items: list of dict with prompt/answer; returns list of new answers."""
    n = len(items)
    law = all(x["tag"] == "law_qa" for x in items)
    sysmsg = SYS_LEGAL if law else SYS_GEN
    parts = []
    for i, x in enumerate(items):
        q = q_of(x["prompt"])[:1800]
        old = str(x.get("old_answer", x.get("answer", "")))[:600]
        extra = "\n注意：上一版改写仍被核查判为有问题；请更仔细核对，宁可不写条号也不要编造。" if strict else ""
        parts.append(f"【{i+1}】题目：{q}\n原答案（有错/答非所问）：{old}{extra}")
    user = "\n\n".join(parts) + f"\n\n请逐条输出重写后的答案，严格输出长度为 {n} 的 JSON 字符串数组，只输出 JSON。"
    txt = call([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}])
    arr = parse_json_array(txt, n)
    if arr:
        return arr
    # fallback: per-item
    out = []
    for x in items:
        q = q_of(x["prompt"])[:1800]
        old = str(x.get("old_answer", x.get("answer", "")))[:600]
        u = (f"题目：{q}\n原答案（有错/答非所问）：{old}\n"
             + ("注意：上一版仍被判有问题；请更严谨，不编造。\n" if strict else "")
             + "请只输出重写后的答案正文（30–250 字）。")
        t = call([{"role": "system", "content": sysmsg}, {"role": "user", "content": u}])
        t = re.sub(r"^(答[:：]\s*|答案[:：]\s*)", "", t.strip()).strip()
        out.append(t[:600] or old)
    return out


def judge_batch(items):
    n = len(items)
    law = all(x["tag"] == "law_qa" for x in items)
    sysmsg = JUDGE_LEGAL if law else JUDGE_GEN
    user = "\n\n".join(f"【{i+1}】题目：{q_of(x['prompt'])[:1200]}\n答案：{str(x['new_answer'])[:800]}"
                       for i, x in enumerate(items))
    user += f"\n\n只输出长度为 {n} 的 JSON 数组，元素为 yes 或 no。"
    txt = call([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}], max_tokens=200, temp=0)
    vals = parse_yesno(txt, n)
    if vals:
        return vals
    out = []
    for x in items:
        u = f"题目：{q_of(x['prompt'])[:1200]}\n答案：{str(x['new_answer'])[:800]}\n\n是否事实正确且回答问题？只回答 yes 或 no。"
        t = call([{"role": "system", "content": sysmsg}, {"role": "user", "content": u}], max_tokens=20, temp=0)
        v = parse_yesno(t, 1)
        out.append(v[0] if v else "unknown")
    return out


def run_parallel(fn, batches, workers):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, batches))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", default=str(ROOT / ".cache/mix_v7.dedup.jsonl"))
    ap.add_argument("--cache", default=str(ROOT / ".cache/sft_fact_cache.json"))
    ap.add_argument("--out", default=str(ROOT / ".cache/law_repair_answers.jsonl"))
    ap.add_argument("--report", default=str(ROOT / ".cache/audit/law_repair_answers_20261216.md"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cache = json.load(open(a.cache, encoding="utf-8"))
    rows = [json.loads(l) for l in open(a.mix, encoding="utf-8") if l.strip()]
    flagged = [r for r in rows if r.get("tag") in TAGS and 15 <= len(str(r.get("answer") or "")) <= 300
               and cache.get(fkey(r)) == "no"]
    if a.limit:
        flagged = flagged[:a.limit]
    print(f"flagged {len(flagged)} (law_qa {sum(1 for r in flagged if r.get('tag')=='law_qa')})", flush=True)
    done = {}
    outp = pathlib.Path(a.out)
    if outp.exists():
        for l in outp.open(encoding="utf-8"):
            if l.strip():
                d = json.loads(l); done[d["key"]] = d
        print("resume done", len(done), flush=True)
    todo = [r for r in flagged if fkey(r) not in done]
    items = [{"key": fkey(r), "tag": r.get("tag"), "prompt": r["prompt"], "old_answer": r["answer"]} for r in todo]

    def save():
        with outp.open("w", encoding="utf-8") as f:
            for d in done.values():
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    t0 = time.time()
    # pass 1 generate
    batches = [items[i:i + a.batch] for i in range(0, len(items), a.batch)]
    print(f"pass1 generate: {len(batches)} batches", flush=True)
    res = []
    for idx, (b, ans) in enumerate(zip(batches, run_parallel(gen_batch, batches, a.workers))):
        for x, y in zip(b, ans):
            x["new_answer"] = y; x["status"] = "pending"; x["attempts"] = 1
            done[x["key"]] = x
        if (idx + 1) % 100 == 0:
            save(); print(f"  gen {idx+1}/{len(batches)} · {time.time()-t0:.0f}s", flush=True)
    save()
    # validate
    def validate(keys, strict_tag=""):
        its = [done[k] for k in keys]
        vbs = [its[i:i + 10] for i in range(0, len(its), 10)]
        vals = run_parallel(judge_batch, vbs, a.workers)
        for b, vs in zip(vbs, vals):
            for x, v in zip(b, vs):
                x["judge"] = v
                x["status"] = "yes" if v == "yes" else ("no" if v == "no" else "unknown")
        return its

    allkeys = list(done.keys())
    print("validate pass1", flush=True)
    validate(allkeys)
    save()
    # pass2 retry non-yes
    retry = [k for k in allkeys if done[k]["status"] != "yes"]
    print(f"retry {len(retry)}", flush=True)
    ritems = [done[k] for k in retry]
    rbs = [ritems[i:i + a.batch] for i in range(0, len(ritems), a.batch)]
    for idx, (b, ans) in enumerate(zip(rbs, run_parallel(lambda bb: gen_batch(bb, strict=True), rbs, a.workers))):
        for x, y in zip(b, ans):
            x["new_answer2"] = y; x["attempts"] = 2
        if (idx + 1) % 100 == 0:
            save(); print(f"  retry {idx+1}/{len(rbs)} · {time.time()-t0:.0f}s", flush=True)
    for k in retry:
        x = done[k]; x["new_answer"] = x.get("new_answer2") or x["new_answer"]
    save()
    print("validate pass2", flush=True)
    validate(retry)
    save()
    # report
    stats = {}
    for d in done.values():
        t = d.get("tag", "?"); s = d.get("status", "?")
        stats.setdefault(t, {}).setdefault(s, 0); stats[t][s] += 1
    total = len(done); yes = sum(1 for d in done.values() if d.get("status") == "yes")
    unresolved = [d for d in done.values() if d.get("status") != "yes"]
    print(f"total {total} yes {yes} unresolved {len(unresolved)}", flush=True)
    rep = [f"# 逐条修复答案报告（{time.strftime('%Y-%m-%d %H:%M')}）\n",
           f"- 共修复 {total} 条（law_qa {sum(1 for d in done.values() if d.get('tag')=='law_qa')}）；改写后核查 yes {yes}，未过 {len(unresolved)}",
           f"- 耗时 {time.time()-t0:.0f}s；明细 `{a.out}`\n", "| tag | yes | no/unknown |", "|---|---:|---:|"]
    for t, st in sorted(stats.items()):
        rep.append(f"| {t} | {st.get('yes',0)} | {sum(v for k,v in st.items() if k!='yes')} |")
    rep.append("\n## 未过核查样例（最多 8 条）\n")
    for d in unresolved[:8]:
        rep.append(f"- [{d.get('tag')}] {d['prompt'][:100].replace(chr(10),' / ')}\n  新答：{d['new_answer'][:160]}")
    rp = pathlib.Path(a.report); rp.parent.mkdir(parents=True, exist_ok=True); rp.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("saved", a.out, a.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
