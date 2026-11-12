# -*- coding: utf-8 -*-
"""抓国家标准目录：标准号 → 标题 / 性质 / 状态 / 发布与实施日期（2026-11-13）

来源：`std.samr.gov.cn` 的公开检索接口（GET，返回 JSON，无需登录）
  https://std.samr.gov.cn/gb/search/gbQueryPage?pageNumber=N&pageSize=100&searchText=
  total ≈ 80,499 条（= 全部国家标准 + 国标委备案）

输出：/root/autodl-tmp/gb_catalog/gb_catalog.jsonl（每行一条，可断点续跑）
之后用它生成「标准号 → 标题」问答，补 SFT 的引证能力。
"""
from __future__ import annotations

import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

OUT = pathlib.Path("/root/autodl-tmp/gb_catalog/gb_catalog.jsonl")
PAGE = 100
SLEEP = 0.35
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json"}
TAG = re.compile(r"<[^>]+>")


def fetch(page: int) -> dict:
    q = urllib.parse.urlencode({"pageNumber": page, "pageSize": PAGE, "searchText": ""})
    url = f"https://std.samr.gov.cn/gb/search/gbQueryPage?{q}"
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return {}


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", TAG.sub("", str(s or ""))).strip()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.is_file():
        for line in OUT.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    print(f"已有 {len(done):,} 条", flush=True)

    first = fetch(1)
    total = int(first.get("total") or 0)
    pages = (total + PAGE - 1) // PAGE
    print(f"总数 {total:,} · {pages} 页", flush=True)

    fh = OUT.open("a", encoding="utf-8")
    n_new = 0
    t0 = time.time()
    for page in range(1, pages + 1):
        d = first if page == 1 else fetch(page)
        rows = d.get("rows") or []
        if not rows:
            print(f"  page {page}: 空，跳过", flush=True)
            continue
        for r in rows:
            rid = str(r.get("id"))
            if rid in done:
                continue
            rec = {
                "id": rid,
                "code": clean(r.get("C_STD_CODE")),
                "title": clean(r.get("C_C_NAME")),
                "nature": clean(r.get("STD_NATURE")),
                "state": clean(r.get("STATE")),
                "issue": clean(r.get("ISSUE_DATE")),
                "act": clean(r.get("ACT_DATE")),
            }
            if not rec["code"] or not rec["title"]:
                continue
            done.add(rid)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_new += 1
        fh.flush()
        if page % 50 == 0:
            el = time.time() - t0
            print(f"  page {page}/{pages} · 新增 {n_new:,} · {el:.0f}s · "
                  f"{(page * PAGE) / max(1, el) * 60:.0f} 条/分", flush=True)
        time.sleep(SLEEP)
    fh.close()
    print(f"完成：新增 {n_new:,} · 合计 {len(done):,} → {OUT}", flush=True)


if __name__ == "__main__":
    main()
