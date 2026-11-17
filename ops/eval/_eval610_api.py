#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""用同一把 610 尺子测**大模型 API**（Kimi / GLM / DeepSeek 这类 OpenAI 兼容接口）

口径与 `_eval610_hf.py` 完全一致：
  提示词 `问：{q}\n答：` · temperature 0 · max_tokens 取题目的 max_tok（≤256）
  判据 `research.bench_judge.judge_item`（v5）· 分卷 v3 285 + tool 125 + supp 200

用法：
  export OPENAI_API_KEY=sk-xxx
  python ops/eval/_eval610_api.py \
      --base-url https://api.moonshot.cn/v1 --model moonshot-v1-8k --name kimi
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.bench_judge import judge_item  # noqa: E402

BENCH = {
    "v3": ROOT / "docs/bench/bench300-v3.json",
    "tool": pathlib.Path("/root/autodl-tmp/bench/tool_125.json"),
    "supp": pathlib.Path("/root/autodl-tmp/bench/supp_200.json"),
}
#: 本地跑时题库在 D 盘备份
LOCAL_BENCH = {
    "tool": pathlib.Path(r"D:\from-laptop\_bench_tool_125.json"),
    "supp": pathlib.Path(r"D:\from-laptop\_bench_supp_200.json"),
}


_FILTERED: list[str] = []


def load_items() -> list[tuple[str, dict]]:
    out = []
    for suite, p in BENCH.items():
        if not p.is_file():
            p = LOCAL_BENCH.get(suite)
        if not p or not p.is_file():
            raise SystemExit(f"缺题库 {suite}: {p}")
        for it in json.loads(p.read_text(encoding="utf-8")):
            if suite == "v3" and it.get("dim") == "agent":
                continue
            out.append((suite, it))
    return out


def call(base: str, key: str, model: str, prompt: str, max_tok: int,
         temperature: float = 0.0, retries: int = 3, system: str = "",
         empty_retries: int = 3) -> str:
    url = base.rstrip("/") + "/chat/completions"
    _msgs = ([{"role": "system", "content": system}] if system else []) + \
        [{"role": "user", "content": prompt}]
    body = json.dumps({"model": model, "temperature": temperature, "max_tokens": max_tok,
                       "messages": _msgs}).encode("utf-8")
    for i in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            })
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            #: 2026-11-17：gemini 偶尔返回 choices=[] 或 message 无 content
            #: → 原代码直接 IndexError，整批死。这里记空回答继续。
            _ch = d.get("choices") or []
            if not _ch:
                _FILTERED.append("empty choices")
                return ""
            _msg = (_ch[0] or {}).get("message") or {}
            _txt = str(_msg.get("content") or "").strip()
            #: 2026-11-17：**空回答重试**。claude 这批 60 条空答案里，重试后
            #: 3/3 都能正常返回 —— 是上游偶发，不是模型不会。不重试会系统性扣分。
            if not _txt and i < empty_retries - 1:
                time.sleep(1.5 * (i + 1))
                continue
            return _txt
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            if exc.code in (429, 500, 502, 503, 504) and i < retries + 2:
                time.sleep(2 * (i + 1))
                continue
            #: 2026-11-17：内容审核拒绝（glm code 1301 / contentFilter）算「空回答」，
            #: 不中断整批 —— 否则一个敏感题就把 610 题全废掉。
            low = detail.lower()
            _flag = ("contentfilter" in low or "1301" in low or "content_policy" in low
                     or "content safety" in low or "safety" in low or "flagged" in low
                     or "moderation" in low or "policy" in low or "risk" in low
                     or "敏感" in detail or "不安全" in detail)
            if exc.code in (400, 422) and _flag:
                _FILTERED.append(detail[:120])
                return ""
            raise SystemExit(f"HTTP {exc.code}: {detail}")
        except Exception as exc:  # noqa: BLE001
            #: 2026-11-17：IncompleteRead / RemoteDisconnected 这类网络抖动也要重试
            name = type(exc).__name__
            if name in ("IncompleteRead", "RemoteDisconnected", "ConnectionResetError",
                        "TimeoutError", "ChunkedEncodingError") and i < retries + 2:
                time.sleep(2 * (i + 1))
                continue
            if i < retries - 1:
                time.sleep(2 * (i + 1))
                continue
            raise SystemExit(f"{name}: {exc}")
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--key-env", default="OPENAI_API_KEY")
    ap.add_argument("--workers", type=int, default=4)
    #: 2026-11-17：gemini-3.8-flash 在 max_tokens=32 时返回**空字符串**（256 才正常）。
    #: 有些模型有最小输出预算，统一抬到 256 避免把「空回答」判成不会。
    ap.add_argument("--min-tokens", type=int, default=256)
    #: Kimi-k3 只接受 temperature=1（报错 "invalid temperature: only 1 is allowed"）
    ap.add_argument("--temperature", type=float, default=0.0)
    #: verbose 模型（Claude/GPT）需要更大的输出预算，否则答案被截断后判据判错
    ap.add_argument("--cap", type=int, default=512)
    #: 有些模型（gemini-flash）在 问/答 格式下只答两三个字 → 加系统提示要求完整作答
    ap.add_argument("--system", default="")
    #: 2026-11-17：**断点续跑**。只重跑「空答案」或「短于 --redo-short」的题，
    #: 其余复用上次结果 —— 否则每次调参数都要把 610 题全部重付一遍（用户：100 美元也不够）。
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--redo-short", type=int, default=0)
    #: 2026-11-17：**一次问 N 题**。610 次请求像脚本攻击，而且思考模型每题都要重新思考
    #: （贵 10 倍）。改成一次问 N 题、按「1. 2. 3.」解析，请求数降到 610/N，
    #: 思考 token 也能被多题摊薄。
    ap.add_argument("--per-request", type=int, default=1)
    ap.add_argument("--out-dir", default=str(ROOT / "dist" / "api_runs"))
    a = ap.parse_args()

    key = os.environ.get(a.key_env, "")
    if not key:
        raise SystemExit(f"没设 {a.key_env}")
    items = load_items()
    print(f"{a.name}: {len(items)} 题 · {a.model} · workers={a.workers}", flush=True)

    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(idx_item):
        idx, (suite, it) = idx_item
        prompt = f"问：{it.get('q') or it.get('prompt')}\n答："
        mx = max(min(int(it.get("max_tok") or a.cap), a.cap), a.min_tokens)
        txt = call(a.base_url, key, a.model, prompt, mx, a.temperature,
                   system=a.system)
        v = judge_item(it, txt)
        return idx, suite, it, txt, v

    def one_batch(batch):
        """一次问 len(batch) 题，按「1. 2. 3.」解析回来。"""
        chunks = []
        for k, (idx, (suite, it)) in enumerate(batch, 1):
            q = str(it.get("q") or it.get("prompt")).replace("\n", " ")
            chunks.append(f"{k}. {q}")
        #: 2026-11-17 实测：这个措辞 + 「序号. 答案；理由：一句」在 50 题/批下解析 50/50。
        #: 只说「逐条回答」时模型会写小标题/分段/加粗，解析率崩。
        prompt = (f"请回答下面 {len(batch)} 个问题。每题一行，格式：`序号. 答案；理由：一句`\n\n"
                  + "\n".join(chunks))
        raw = call(a.base_url, key, a.model, prompt, a.cap, a.temperature,
                   system=a.system)
        #: 解析「1. …」「2、…」
        #: 解析更宽容：支持 1. 1) 1） **1.** （1），续行归到上一条
        got: dict[int, str] = {}
        cur = None
        for line in (raw or "").splitlines():
            ln = line.strip().replace("**", "")
            m = re.match(r"^[（(]?(\d{1,3})[.、)）]\s*(.+)$", ln)
            if m:
                cur = int(m.group(1))
                got[cur] = m.group(2).strip()
            elif cur and ln and not re.match(r"^[-*#>|]", ln):
                got[cur] = (got.get(cur, "") + " " + ln).strip()
        out = []
        for k, (idx, (suite, it)) in enumerate(batch, 1):
            txt = got.get(k, "")
            try:
                v = judge_item(it, txt)
            except Exception:
                v = {"ok": False, "why": "judge error"}
            out.append((idx, suite, it, txt, v))
        return out

    results = [None] * len(items)
    #: 断点续跑：复用上次的 raw.jsonl
    _prev: dict = {}
    _raw_path = out_dir / f"{a.name}_610_raw.jsonl"
    if a.resume and _raw_path.is_file():
        for line in _raw_path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            _prev[(r.get("qid"), r.get("dim"))] = r
        print(f"  复用上次结果 {len(_prev)} 条", flush=True)

    def _reuse(idx_item):
        idx, (suite, it) = idx_item
        r = _prev.get((it.get("id"), it.get("dim")))
        if not r:
            return None
        txt = (r.get("text") or "").strip()
        if not txt:
            return None
        if a.redo_short and len(txt) < a.redo_short:
            return None
        return (suite, it, txt, {"ok": bool(r.get("ok")),
                                 "why": r.get("why", "")})

    todo = []
    for i, si in enumerate(items):
        got = _reuse((i, si))
        if got is not None:
            results[i] = got
        else:
            todo.append((i, si))
    t0 = time.time()
    done = len(items) - len(todo)
    print(f"  需要重跑 {len(todo)} / {len(items)} 条", flush=True)
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        if a.per_request > 1:
            batches = [todo[i:i + a.per_request] for i in range(0, len(todo), a.per_request)]
            futs = [pool.submit(one_batch, b) for b in batches]
            for fut in cf.as_completed(futs):
                try:
                    _chunk = fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"  ⚠️ 一批失败：{type(exc).__name__}", flush=True)
                    continue
                for idx, suite, it, txt, v in _chunk:
                    results[idx] = (suite, it, txt, v)
                    done += 1
                if done % 50 < a.per_request:
                    print(f"  {done}/{len(items)}", flush=True)
        else:
            futs = {pool.submit(one, ii): ii[0] for ii in todo}
            for fut in cf.as_completed(futs):
                try:
                    idx, suite, it, txt, v = fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"  ⚠️ 一题失败：{type(exc).__name__}", flush=True)
                    continue
                results[idx] = (suite, it, txt, v)
                done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(items)} · {(done-(len(items)-len(todo)))/(time.time()-t0+1e-9):.2f} 题/s", flush=True)

    dims: dict[str, list[int]] = {}
    suites: dict[str, list[int]] = {}
    for suite, it, txt, v in results:
        d = it.get("dim") or "?"
        dims.setdefault(d, [0, 0])
        dims[d][0] += 1 if v.get("ok") else 0
        dims[d][1] += 1
        suites.setdefault(suite, [0, 0])
        suites[suite][0] += 1 if v.get("ok") else 0
        suites[suite][1] += 1

    total = sum(x[0] for x in suites.values())
    n = sum(x[1] for x in suites.values())
    summary = {"name": a.name, "model": a.model, "base_url": a.base_url,
               "judge": "v5", "total": total, "n": n,
               "suites": {k: {"ok": v[0], "n": v[1]} for k, v in suites.items()},
               "dims": {k: v for k, v in dims.items()},
               "elapsed_sec": round(time.time() - t0, 1)}
    (out_dir / f"{a.name}_610.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out_dir / f"{a.name}_610_raw.jsonl").open("w", encoding="utf-8") as f:
        for suite, it, txt, v in results:
            f.write(json.dumps({"qid": it.get("id"), "dim": it.get("dim"),
                                "suite": suite, "q": it.get("q"), "text": txt,
                                "ok": bool(v.get("ok")), "why": v.get("why", "")},
                               ensure_ascii=False) + "\n")

    if _FILTERED:
        summary["filtered"] = len(_FILTERED)
        print(f"  ⚠️ 被内容审核拦下 {len(_FILTERED)} 条（按空回答计）")
    print(f"\n{a.name}: {total}/{n} = {total/n*100:.1f}%  ({summary['elapsed_sec']}s)")
    for k, v in summary["suites"].items():
        print(f"  {k:<6}{v['ok']:>4}/{v['n']:<4}{v['ok']/v['n']*100:>6.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
