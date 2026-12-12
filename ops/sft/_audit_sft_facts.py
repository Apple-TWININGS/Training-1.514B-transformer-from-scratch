# -*- coding: utf-8 -*-
"""SFT 数据事实抽检（训练前强制闸门）

用法：
    python ops/sft/_audit_sft_facts.py --sft /path/mix.jsonl --n 120 \
        --tags knowledge,know,domain,law_qa,biz --out .cache/audit_mixv5.json

规则：
- 只抽事实型 tag（默认 knowledge,know,domain,law_qa,biz,calc 之外的知识类）
- 每批 10 条问 DeepSeek：“答案是否事实正确且回答了问题？”只输出 JSON 数组 yes/no
- 输出错误率；`--max-rate 0.30` 超阈值时退出码 2（供流水线拦截）
- 结果缓存到 .cache/sft_fact_cache.json，重复跑不花钱

注意：key 从环境变量 DEEPSEEK_API_KEY 或 .cache/_ds_key.txt 读取，不写进仓库。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/sft_fact_cache.json"


def get_key() -> str:
    k = os.environ.get("DEEPSEEK_API_KEY")
    if not k:
        p = ROOT / ".cache/_ds_key.txt"
        if p.exists():
            k = p.read_text(encoding="utf-8").strip()
    if not k:
        raise SystemExit("缺少 DEEPSEEK_API_KEY")
    return k


KEY = get_key()
URL = "https://api.deepseek.com/chat/completions"

SYS = ("你是严格的事实核查员。对每个「问题+答案」判断答案是否**事实正确**且回答了问题。"
       "只输出 JSON 数组，元素为 yes 或 no，不要解释。")


def load_cache() -> dict:
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(c: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")


def _parse_verdicts(text: str, n: int) -> list[str]:
    """从模型输出解析 n 个 yes/no；优先 JSON 数组，其次按出现顺序取 yes/no。"""
    import re
    text = text.strip()
    # 1) JSON 数组
    m = re.search(r"\[.*?\]", text, re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list) and len(arr) == n:
                return ["yes" if str(v).strip().lower().startswith("y") else
                        ("no" if str(v).strip().lower().startswith("n") else "unknown")
                        for v in arr]
        except Exception:
            pass
    # 2) 按顺序抓 yes/no / 是/否 / 正确/错误
    toks = re.findall(r"\b(yes|no)\b|(是|否|正确|错误)", text.lower())
    vals = []
    for a, b in toks:
        v = a or b
        if v in ("yes", "是", "正确"):
            vals.append("yes")
        elif v in ("no", "否", "错误"):
            vals.append("no")
    if len(vals) == n:
        return vals
    return []


def ask_batch(items: list[tuple[str, str]]) -> list[str]:
    if not items:
        return []
    payload = "\n\n".join(
        f"【题{i+1}】问题：{q[:500]}\n答案：{a[:800]}" for i, (q, a) in enumerate(items))
    body = {"model": "deepseek-chat",
            "messages": [{"role": "system", "content": SYS},
                         {"role": "user", "content": payload}],
            "temperature": 0}

    def call(txt):
        b = dict(body)
        b["messages"] = [{"role": "system", "content": SYS}, {"role": "user", "content": txt}]
        req = urllib.request.Request(URL, data=json.dumps(b).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.loads(r.read().decode())
        return out["choices"][0]["message"]["content"]

    try:
        vals = _parse_verdicts(call(payload + "\n\n只输出 JSON 数组，如 [\"yes\",\"no\"]。"), len(items))
        if len(vals) == len(items):
            return vals
    except Exception:
        pass
    # 逐条兜底
    out = []
    for it in items:
        try:
            one = f"【题1】问题：{it[0][:500]}\n答案：{it[1][:800]}\n\n事实是否正确？只回答 yes 或 no。"
            v = _parse_verdicts(call(one), 1)
            out.append(v[0] if len(v) == 1 else "unknown")
        except Exception:
            out.append("unknown")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--tags", default="knowledge,know,domain,law_qa,biz,wikidata,k12,english_v4")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-rate", type=float, default=0.30)
    ap.add_argument("--short-only", type=int, default=1, help="只抽短答（15–300 字），长答案容易误判")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tags = set(t.strip() for t in a.tags.split(",") if t.strip())
    rows = []
    for line in pathlib.Path(a.sft).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("tag") in tags and d.get("prompt") and d.get("answer"):
            if a.short_only and not (15 <= len(str(d["answer"])) <= 300):
                continue
            rows.append(d)
    if not rows:
        print("没有匹配 tag 的行"); return 1
    rnd = random.Random(7)
    sample = rnd.sample(rows, min(a.n, len(rows)))
    print(f"候选 {len(rows)} 行，抽检 {len(sample)} 行，tags={sorted(tags)}")

    cache = load_cache()
    todo, keys = [], []
    for d in sample:
        k = hashlib.sha1((str(d["prompt"])[:400] + "\x00" + str(d["answer"])[:600]).encode()).hexdigest()
        keys.append(k)
        if k not in cache:
            todo.append((str(d["prompt"]), str(d["answer"])))

    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f"缓存命中 {len(sample)-len(todo)}，需核查 {len(todo)}（{len(batches)} 批）")

    def run(b):
        try:
            return ask_batch(b)
        except Exception as ex:
            print("batch fail -> per-item retry", str(ex)[:60])
            out = []
            for it in b:
                try:
                    v = ask_batch([it])
                    out.append(v[0] if len(v) == 1 else "unknown")
                except Exception:
                    out.append("unknown")
            return out

    verdicts = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(run, batches):
            verdicts.extend(res)
    # 写回缓存
    vi = 0
    for k, d in zip(keys, sample):
        if k in cache:
            continue
        v = verdicts[vi] if vi < len(verdicts) else "unknown"
        vi += 1
        if v != "unknown":
            cache[k] = v
    save_cache(cache)

    got = [cache[k] for k in keys]
    wrong = sum(1 for v in got if v == "no")
    unknown = sum(1 for v in got if v == "unknown")
    rate = wrong / max(1, len(got) - unknown)
    print(f"结果：检查 {len(got)-unknown}，事实错误 {wrong}，错误率 {100*rate:.1f}%，unknown {unknown}")
    # 打印错误样例
    shown = 0
    bad_path = pathlib.Path(a.out).with_suffix(".wrong.jsonl") if a.out else None
    if bad_path:
        bad_path.parent.mkdir(parents=True, exist_ok=True)
        with bad_path.open("w", encoding="utf-8") as f:
            for d, k in zip(sample, keys):
                if cache.get(k) == "no" and shown < 40:
                    f.write(json.dumps({"prompt": str(d["prompt"])[:400],
                                        "answer": str(d["answer"])[:800],
                                        "tag": d.get("tag")}, ensure_ascii=False) + "\n")
                    shown += 1
    print(f"错误样例已写入 {bad_path}（{shown} 条）")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(
            {"sft": a.sft, "checked": len(got) - unknown, "wrong": wrong,
             "rate": round(rate, 4), "tags": sorted(tags), "samples": shown}, ensure_ascii=False, indent=1),
            encoding="utf-8")
    if rate > a.max_rate:
        print(f"[FAIL] 超过阈值 {a.max_rate:.0%}，禁止进入训练")
        return 2
    print(f"[OK] 低于阈值 {a.max_rate:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
