# -*- coding: utf-8 -*-
"""探测 std.samr.gov.cn 的 JSON 字段结构（2026-11-13）"""
import json
import sys
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "application/json"}


def fetch(params: dict) -> dict:
    q = urllib.parse.urlencode(params)
    url = f"https://std.samr.gov.cn/gb/search/gbQueryPage?{q}"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def main():
    for st in ("19001", ""):
        d = fetch({"pageNumber": 1, "pageSize": 3, "searchText": st})
        print(f"\n=== searchText={st!r} · total={d.get('total')} ===")
        rows = d.get("rows") or []
        if rows:
            print("字段:", list(rows[0].keys()))
            for r in rows[:2]:
                print(json.dumps(r, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
