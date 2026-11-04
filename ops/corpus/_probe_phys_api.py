"""测 phys 主机能不能用「按数字 id」的 deki API（之前的 403 是按路径调用）。"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}


def api(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as f:
            return f.status, f.read(3000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(300).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


for u in ("https://phys.libretexts.org/@api/deki/pages/1940/subpages?dream.out.format=json",
          "https://phys.libretexts.org/@api/deki/pages/1940/contents?dream.out.format=json",
          "https://phys.libretexts.org/@api/deki/pages/=Bookshelves/subpages?dream.out.format=json"):
    st, body = api(u)
    print(st, u)
    print("   ", " ".join(body[:200].split()))
    if st == 200:
        try:
            d = json.loads(body if len(body) > 50 else "{}")
            subs = d.get("page.subpage") or []
            print("    子页", len(subs), [s.get("uri.ui") for s in subs[:3]])
        except Exception as e:  # noqa: BLE001
            print("    parse err", e)
