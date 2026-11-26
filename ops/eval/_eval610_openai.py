# -*- coding: utf-8 -*-
"""用 OpenAI 兼容端点跑 610（2026-11-26，通用版，用于 Qwen MaaS 等）。

协议与历史外部评测一致：提示 `问：{q}\\n答：`，temperature 0，max_tokens 取题目的 max_tok（≤256），
分卷 v3 285 + tool 125 + supp 200 = 610。默认尝试关闭 thinking（Qwen 混合推理模型），失败则退回。

用法：
  $env:API_KEY=...
  python ops/eval/_eval610_openai.py --base-url https://.../v1 --model qwen4-max --name qwen4max
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = [("v3", ROOT / "docs/bench/bench300-v3-1123.json"),
         ("tool", ROOT / "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json"),
         ("supp", ROOT / "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json")]


def load_items() -> list[tuple[str, dict]]:
    out = []
    for suite, p in BENCH:
        for it in json.loads(p.read_text(encoding="utf-8")):
            if suite == "v3" and it.get("dim") == "agent":
                continue
            out.append((suite, it))
    return out


def call(base_url: str, key: str, model: str, prompt: str, max_tok: int, retries: int = 4) -> str:
    payload0 = {"model": model, "temperature": 0,
                "max_tokens": max(16, min(int(max_tok or 256), 256)),
                "messages": [{"role": "user", "content": prompt}]}
    payload = {**payload0, "enable_thinking": False}   # 先关 thinking
    ua = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
    for i in range(retries):
        try:
            req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": "Bearer " + key,
                                                  "User-Agent": ua, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            ch = d.get("choices") or []
            if not ch:
                time.sleep(1.0); continue
            txt = str(((ch[0] or {}).get("message") or {}).get("content") or "").strip()
            if not txt and "enable_thinking" in payload:
                payload = dict(payload0)   # 空 → 去掉 enable_thinking 重试
                time.sleep(0.3); continue
            return txt
        except urllib.error.HTTPError as ex:
            if ex.code == 400 and "enable_thinking" in payload:
                payload = dict(payload0); continue
            if ex.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (i + 1)); continue
            return f"[ERR {ex.code}]"
        except Exception:  # noqa: BLE001
            time.sleep(1.5 * (i + 1))
    return ""

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    key = os.environ.get("API_KEY", "")
    if not key:
        print("缺少 API_KEY"); return 1
    items = load_items()
    print(f"{a.name}: 题目 {len(items)} 条", flush=True)

    def work(job):
        suite, it = job
        ans = call(a.base_url, key, a.model, f"问：{it['q']}\n答：", it.get("max_tok") or 256)
        return {"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"), "text": ans}

    t0 = time.time()
    out = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, r in enumerate(ex.map(work, items), 1):
            out.append(r)
            if k % 100 == 0:
                print(f"  {k}/{len(items)} {time.time()-t0:.0f}s", flush=True)
    out.sort(key=lambda r: (r["suite"], r["qid"]))
    p = pathlib.Path(a.out or f".cache/{a.name}_610_raw.jsonl")
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    empty = sum(1 for r in out if not (r["text"] or "").strip())
    print(f"写出 {p} · {len(out)} 条 · 空 {empty} · {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
