# -*- coding: utf-8 -*-
"""用 Qwen MaaS 的 **Responses API** 跑 610（2026-11-26）。

为什么不用 chat/completions：qwen4-max 等混合推理模型默认 thinking，256 token 预算会被
reasoning 吃光，content 返回空。Responses API 支持 enable_thinking=False 直接给最终答案，
与历史外部评测口径（问/答、temperature 0、≤256 token）一致。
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
BASE = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"


def load_items() -> list[tuple[str, dict]]:
    out = []
    for suite, p in BENCH:
        for it in json.loads(p.read_text(encoding="utf-8")):
            if suite == "v3" and it.get("dim") == "agent":
                continue
            out.append((suite, it))
    return out


def call(key: str, model: str, prompt: str, max_tok: int, retries: int = 4) -> str:
    payload = {"model": model, "input": prompt, "enable_thinking": False,
               "max_output_tokens": max(16, min(int(max_tok or 256), 256))}
    for i in range(retries):
        try:
            req = urllib.request.Request(BASE + "/responses", data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            texts = []
            for o in d.get("output") or []:
                if o.get("type") == "message":
                    for c in o.get("content") or []:
                        if c.get("type") == "output_text":
                            texts.append(str(c.get("text") or ""))
            return "\n".join(texts).strip()
        except urllib.error.HTTPError as ex:
            if ex.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (i + 1)); continue
            return f"[ERR {ex.code}]"
        except Exception:  # noqa: BLE001
            time.sleep(1.5 * (i + 1))
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    key = os.environ.get("API_KEY", "")
    if not key:
        print("缺少 API_KEY"); return 1
    items = load_items()
    print(f"{a.name} ({a.model}): 题目 {len(items)}", flush=True)

    def work(job):
        suite, it = job
        ans = call(key, a.model, f"问：{it['q']}\n答：", it.get("max_tok") or 256)
        return {"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"), "text": ans}

    t0 = time.time(); out = []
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
