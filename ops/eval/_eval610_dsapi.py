# -*- coding: utf-8 -*-
"""用 DeepSeek 官方 API 重新跑一遍 610（2026-11-26）。

目的：DeepSeek-Flash 是代表性 API 模型，历史答卷未归档、只有旧判据 532 分。
这里用官方 API（base=https://api.deepseek.com/v1, model=deepseek-chat）按与本地评测
完全相同的协议重新生成 610 份答卷（提示 `问：{q}\\n答：`、temperature 0、max_tokens 按题目），
再用规则判据 + DeepSeek 语义重判两套口径打分，写回合并榜。

用法：
  $env:DEEPSEEK_API_KEY=...
  python ops/eval/_eval610_dsapi.py --out .cache/deepseek_flash_610_raw.jsonl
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
BASE = "https://api.deepseek.com/v1"
MODEL = "deepseek-chat"


def load_items() -> list[tuple[str, dict]]:
    out = []
    for suite, p in BENCH:
        for it in json.loads(p.read_text(encoding="utf-8")):
            if suite == "v3" and it.get("dim") == "agent":
                continue
            out.append((suite, it))
    return out


def call(key: str, prompt: str, max_tok: int, retries: int = 4) -> str:
    body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": max(16, min(int(max_tok or 256), 256)),
                       "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
    for i in range(retries):
        try:
            req = urllib.request.Request(BASE + "/chat/completions", data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            ch = d.get("choices") or []
            if not ch:
                time.sleep(1.0); continue
            return str(((ch[0] or {}).get("message") or {}).get("content") or "").strip()
        except urllib.error.HTTPError as ex:
            if ex.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (i + 1)); continue
            return f"[ERR {ex.code}]"
        except Exception:  # noqa: BLE001
            time.sleep(1.5 * (i + 1))
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".cache/deepseek_flash_610_raw.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        print("缺少 DEEPSEEK_API_KEY"); return 1
    items = load_items()
    print(f"题目 {len(items)} 条，开始生成…", flush=True)

    def work(job):
        suite, it = job
        prompt = f"问：{it['q']}\n答："
        ans = call(key, prompt, it.get("max_tok") or 256)
        return {"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"), "text": ans}

    t0 = time.time()
    out = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, r in enumerate(ex.map(work, items), 1):
            out.append(r)
            if k % 50 == 0:
                print(f"  {k}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    out.sort(key=lambda r: (r["suite"], r["qid"]))
    p = pathlib.Path(a.out)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    empty = sum(1 for r in out if not (r["text"] or "").strip())
    print(f"写出 {p} · {len(out)} 条 · 空答案 {empty} · 用时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
