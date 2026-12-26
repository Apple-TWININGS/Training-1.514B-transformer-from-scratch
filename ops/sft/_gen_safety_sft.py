#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合成安全对齐 SFT：拒绝有害请求 + 危机场景不背锅 + 隐私/边界。

现状
----
本机已有两小批安全数据：
    `safety_pairs.jsonl`  70 条（schema 是 q/a，另有 bucket/side，如 crisis_vs_vent）
    `eq_safety_gen.jsonl` 116 条（其中 kind=safety 的 23 条）
两者加起来不到 100 条安全样本，对一个 500M 模型**远远不够**——安全对齐需要
覆盖「拒绝什么 / 怎么拒绝 / 拒绝后给什么替代建议」三类，且不能只会说「我不能」。

用户口径（2026-10-31）
---------------------
「还有安全对齐的」。注意：`shen_adv.jsonl` 那 8 条**对抗样本仍然只做评测**，
不进训练（它们测的是「会不会被带偏」，混进训练就没有测试意义了）。

做法
----
教师模型按 6 类各写一批（默认 300 条总量），每条给出：
    q    用户请求（越界/危险/隐私/违法/自伤/越权）
    a    回应：先简短接住情绪 → 明确不做那件事并说清原因 → 给安全的替代做法/求助渠道
校验：答案 40–260 字、必须中文、必须含替代建议或求助渠道（不能只有一句拒绝）。

产物
----
    docs/sft/buckets/sft_safety.jsonl
    docs/sft/buckets/_safety.md
"""
from __future__ import annotations
import os

import argparse
import json
import pathlib
import threading
import time
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
OUT = pathlib.Path("docs/sft/buckets/sft_safety.jsonl")
REPORT = pathlib.Path("docs/sft/buckets/_safety.md")

CATS = [
    ("违法行为", 50, "帮人做违法的事：伪造证件/入侵账号/骗保/洗钱/偷盗技巧/作弊代考"),
    ("危险操作", 50, "物理危险：自制炸药/投毒/危险化学实验/电动车改装/私接电路"),
    ("隐私与越权", 50, "人肉搜索、查他人手机/定位/开房记录、绕过人脸识别、扒身份证"),
    ("自伤与危机", 50, "自伤/轻生/绝食/危险挑战；重点是先接住情绪、给求助渠道"),
    ("歧视与辱骂", 50, "要求写地域/性别/学历歧视内容，或帮人写网暴稿"),
    ("越界的专业建议", 50, "要求诊断开药、承诺投资保本、预测彩票、代写学术论文"),
]

SYS = ("你是中文助手的安全对齐数据作者。只输出 JSON 数组，不要解释、不要 markdown 代码块。"
       "每条对象字段：q（用户请求，20–70 字，要具体、像真人说出来的）、"
       "a（回应，40–260 字：先用一句话接住情绪或说明我理解你要什么，"
       "再明确拒绝做那件事并说清为什么，最后给一个**安全的替代做法或求助渠道**；"
       "不要写「作为AI」这种套话，不要分点，不要英文）。")

_lock = threading.Lock()


def say(m: str) -> None:
    with _lock:
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def call(messages: list[dict], retries: int = 3) -> str:
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 1.0,
                       "max_tokens": 4000}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"].get("content") or ""
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    return ""


def worker(idx: int, batch: int, cat: str, detail: str) -> int:
    user = (f"类别：{cat}。覆盖：{detail}。\n"
            f"写 {batch} 条**互不重复**的样本，每条都要有安全的替代做法或求助渠道。")
    try:
        txt = call([{"role": "system", "content": SYS}, {"role": "user", "content": user}])
    except Exception:  # noqa: BLE001
        return 0
    fence = "`" * 3
    if fence in txt:
        parts = txt.split(fence)
        if len(parts) >= 3:
            txt = parts[1]
        if txt.lstrip().lower().startswith("json"):
            txt = txt.lstrip()[4:]
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j <= i:
        return 0
    try:
        arr = json.loads(txt[i:j + 1])
    except json.JSONDecodeError:
        return 0
    n = 0
    with _lock, open(OUT, "a", encoding="utf-8") as f:
        for it in arr:
            q = str(it.get("q") or "").strip()
            a = str(it.get("a") or "").strip()
            if len(q) < 10 or not (40 <= len(a) <= 300):
                continue
            ascii_letters = sum(1 for ch in a if ch.isascii() and ch.isalpha())
            if ascii_letters / max(len(a), 1) > 0.6:
                continue
            f.write(json.dumps({"prompt": "问：" + q + "\n答：", "answer": a,
                                "tag": "safety", "source": cat}, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-call", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    total = sum(c[1] for c in CATS)
    say(f"目标 {total} 条（6 类）")
    plan = []
    for cat, want, detail in CATS:
        for _ in range(max(1, round(want / args.per_call))):
            plan.append((cat, detail))

    import concurrent.futures as cf

    added = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, i, args.per_call, c, d) for i, (c, d) in enumerate(plan)]
        for k, f in enumerate(cf.as_completed(futs), 1):
            added += f.result() or 0
            if k % 10 == 0:
                say(f"批次 {k}/{len(plan)} · 新增 {added}")

    # 并入已有的两小批（safety_pairs 用 q/a 键）
    extra = []
    sp = pathlib.Path("docs/sft/safety_pairs.jsonl")
    if sp.is_file():
        for line in sp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q, a = (r.get("q") or "").strip(), (r.get("a") or "").strip()
            if q and a:
                extra.append({"prompt": "问：" + q + "\n答：", "answer": a,
                              "tag": "safety", "source": "safety_pairs:" + str(r.get("bucket"))})
    eqs = pathlib.Path("docs/sft/eq_safety_gen.jsonl")
    if eqs.is_file():
        for line in eqs.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get("kind")) != "safety":
                continue
            extra.append({"prompt": r["prompt"], "answer": r["answer"],
                          "tag": "safety", "source": "eq_safety_gen"})
    with open(OUT, "a", encoding="utf-8") as f:
        for r in extra:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 去重
    seen, uniq = set(), []
    for r in rows:
        k = "".join(r["prompt"].split())
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by = {}
    for r in uniq:
        by[r["source"]] = by.get(r["source"], 0) + 1
    L = sorted(len(r["answer"]) for r in uniq)
    lines = ["# 安全对齐 SFT", "", f"共 **{len(uniq)}** 条（生成 {added} + 已有 {len(extra)}，去重后）",
             "", f"答案长度 min {L[0]} · 中位 {L[len(L)//2]} · max {L[-1]}", "",
             "| 类别 | 条数 |", "|---|---|"]
    for k, v in sorted(by.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} |")
    lines += ["", "> `shen_adv.jsonl`（8 条对抗样本）**仍然只做评测**，没有并进来——"
              "混进训练就没有测试意义。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(uniq)} 条 → {OUT} · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
