#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""造 `sft_code_zh` 桶：**中文指令 + 只给代码**。

为什么必须单独造
----------------
评测证据（2026-10-31）：`sft_arm2` 在 25 道 code 题上 **0 通过，而且答案是空字符串**。
同时 `sft_code` 的 4,426 条是 LeetCode 题解，题面是英文（`Given an array of integers...`）
—— 模型学会的是「英文题面 → 代码」，中文一问就不说话了。

所以这个桶要有三件事：
1. **题面全中文**（`用 Python 写一个函数：判断一个整数是不是质数。`）；
2. **答案只有代码**，且代码里**不许有中文**（bench 的净化闸会因此判失败）；
3. 题型覆盖 bench 那 25 题的形状（质数/反转/回文/最大值/计数/交换/排序/查找/FizzBuzz…）。

两个来源
--------
* A. 存量 LeetCode 答案（`docs/sft/buckets_final/sft_code.jsonl`）→ 让教师模型把英文题面
  **改写成中文指令**，答案沿用原代码（代码是可信的，题面才需要换）；
* B. 教师模型**新写**一批中文小题（重写措辞，不抄 bench 原题），答案只给代码。

产物
----
    docs/sft/buckets_final2/sft_code_zh.jsonl
    docs/sft/buckets_final2/_code_zh.md
"""
from __future__ import annotations
import os

import argparse
import json
import pathlib
import re
import threading
import time
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
SRC = pathlib.Path("docs/sft/buckets_final/sft_code.jsonl")
OUTDIR = pathlib.Path("docs/sft/buckets_final2")
OUT = OUTDIR / "sft_code_zh.jsonl"
REPORT = OUTDIR / "_code_zh.md"

CJK = re.compile(r"[\u4e00-\u9fff]")
FENCE = "`" * 3
_lock = threading.Lock()


def say(m: str) -> None:
    with _lock:
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def call(messages: list[dict], retries: int = 3) -> str:
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 1.0,
                       "max_tokens": 3000}).encode()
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


def strip_code(answer: str) -> str:
    """去掉围栏、去掉中文注释行（bench 净化闸不许代码里有中文）。"""
    a = answer.replace(FENCE + "python", "").replace(FENCE + "cpp", "").replace(FENCE, "")
    keep = []
    for ln in a.splitlines():
        s = ln.strip()
        if s.startswith("#") and CJK.search(s):
            continue                      # 中文注释整行删
        if s.startswith("//") and CJK.search(s):
            continue
        if CJK.search(s) and not s.startswith(("\"", "'")):
            # 行内混中文（注释或说明）→ 去掉中文片段
            s2 = re.sub(r"[（(]?\s*[\u4e00-\u9fff][^#\"']*", "", s).rstrip()
            if not s2.strip():
                continue
            keep.append(s2)
        else:
            keep.append(ln)
    return "\n".join(keep).strip()


def balanced(code: str) -> bool:
    for l, r in (("{", "}"), ("(", ")"), ("[", "]")):
        if code.count(l) != code.count(r):
            return False
    return True


def translate_batch(items: list[dict]) -> list[dict]:
    """把一批英文 LeetCode 题面改写成中文指令（答案不动）。"""
    payload = [{"i": i, "q": it["prompt"][:600]} for i, it in enumerate(items)]
    user = ("下面是一批英文算法题题面。请把每一条改写成**一句中文指令**（20–45 字），"
            "格式统一为「用 Python 写一个函数：<要做什么>」，保留关键约束（如不能重复、返回什么）。"
            "只输出 JSON 数组，每项 {\"i\": 序号, \"zh\": \"中文指令\"}。\n\n"
            + json.dumps(payload, ensure_ascii=False))
    txt = call([{"role": "user", "content": user}])
    fence = "`" * 3
    if fence in txt:
        parts = txt.split(fence)
        if len(parts) >= 3:
            txt = parts[1]
        if txt.lstrip().lower().startswith("json"):
            txt = txt.lstrip()[4:]
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j <= i:
        return []
    try:
        arr = json.loads(txt[i:j + 1])
    except json.JSONDecodeError:
        return []
    out = []
    for it in arr:
        k = it.get("i")
        zh = str(it.get("zh") or "").strip()
        if isinstance(k, int) and 0 <= k < len(items) and len(zh) >= 10 and CJK.search(zh):
            out.append({"zh": zh, "code": strip_code(items[k]["answer"])})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leetcode", type=int, default=600, help="从存量 LeetCode 改写多少条")
    ap.add_argument("--fresh", type=int, default=200, help="教师新写多少条中文小题")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    say(f"存量 LeetCode {len(rows)} 条，取前 {args.leetcode} 条改写题面")
    picked = rows[:args.leetcode]

    import concurrent.futures as cf

    batches = [picked[i:i + 8] for i in range(0, len(picked), 8)]
    got: list[dict] = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(translate_batch, b): b for b in batches}
        for k, f in enumerate(cf.as_completed(futs), 1):
            try:
                g = f.result()
            except Exception:  # noqa: BLE001
                continue
            for item in g:
                item["src"] = "leetcode_zh"
            got.extend(g)
            if k % 10 == 0:
                say(f"  改写批次 {k}/{len(batches)} · 已得 {len(got)} 条")
    say(f"改写完成 {len(got)} 条")

    # 新写的小题
    fresh = []
    if args.fresh:
        kinds = ["质数判断", "字符串反转", "回文判断", "列表最大值", "字符计数", "交换变量",
                 "冒泡排序", "二分查找", "阶乘", "斐波那契", "FizzBuzz", "去重保序",
                 "列表求和", "找出出现次数最多的元素", "判断括号是否配对"]
        per = max(1, args.fresh // len(kinds))
        tasks = [(k, per) for k in kinds]
        def gen_one(kind: str, n: int) -> list[dict]:
            user = (f"出 {n} 道**中文**编程小题，题型：{kind}。"
                    "每条 {\"q\": \"用 Python 写一个函数：<具体要求，20–45字>\", \"code\": \"<可直接运行的 Python 代码>\"}。"
                    "代码里**不许有中文**（不要中文注释），函数名用英文小写下划线。只输出 JSON 数组。")
            try:
                txt = call([{"role": "user", "content": user}])
            except Exception:  # noqa: BLE001
                return []
            fence = "`" * 3
            if fence in txt:
                parts = txt.split(fence)
                if len(parts) >= 3:
                    txt = parts[1]
            i, j = txt.find("["), txt.rfind("]")
            if i < 0 or j <= i:
                return []
            try:
                arr = json.loads(txt[i:j + 1])
            except json.JSONDecodeError:
                return []
            return [{"zh": str(x.get("q") or ""), "code": strip_code(str(x.get("code") or ""))}
                    for x in arr]
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for k, res in enumerate(ex.map(lambda t: gen_one(*t), tasks), 1):
                fresh.extend(res)
                say(f"  新写 {k}/{len(tasks)} · 累计 {len(fresh)}")
    say(f"新写完成 {len(fresh)} 条")

    # 合并 + 校验
    merged, seen = [], set()
    for r in got + fresh:
        zh, code = r["zh"].strip(), r["code"].strip()
        if not zh or not code or len(code) < 30:
            continue
        if CJK.search(code):
            continue
        if not balanced(code):
            continue
        key = "".join(zh.split())
        if key in seen:
            continue
        seen.add(key)
        merged.append({"prompt": "问：" + zh + "\n答：", "answer": code,
                       "tag": "code_zh", "source": "leetcode_zh" if r in got else "fresh"})
    with open(OUT, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = sorted(len(r["answer"]) for r in merged)
    lines = ["# sft_code_zh（中文指令 · 只给代码）", "",
             f"共 **{len(merged)}** 条", "",
             f"代码长度 min {L[0]} · 中位 {L[len(L) // 2]} · max {L[-1]}" if L else "",
             "", "判据（造的时候就卡死）：",
             "* 题面必须含中文、长度 ≥10 字；",
             "* 答案里**不许有中文**（bench 净化闸）；",
             "* 括号必须配对；",
             "* 题面去重。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    say(f"→ {OUT}（{len(merged)} 条）· 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
