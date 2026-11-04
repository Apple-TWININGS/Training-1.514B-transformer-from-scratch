"""探 LibreTexts（MindTouch/deki）到底有哪些接口能用。

只打印状态码和响应前若干字节，不发大请求，不动磁盘。
目标：确定「列子页面」和「取正文」两个接口，再据此写正式抓取脚本。
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}
HOSTS = ["chem.libretexts.org", "phys.libretexts.org"]

PROBES = [
    # 经典 deki API：子页面列表
    ("subpages", "https://{h}/@api/deki/pages/=Bookshelves/subpages?dream.out.format=json"),
    # 页面信息（含 id）
    ("pageinfo", "https://{h}/@api/deki/pages/=Bookshelves?dream.out.format=json"),
    # 正文
    ("contents", "https://{h}/@api/deki/pages/=Bookshelves/contents?dream.out.format=json"),
    # 旧式：根路径 JSON
    ("rootjson", "https://{h}/?dream.out.format=json"),
    # sitemap（有时能一把拿到全站 URL）
    ("sitemap", "https://{h}/@api/deki/site/sitemap?dream.out.format=json"),
]


def probe(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=40) as f:
            body = f.read(4000)
            return f.status, body.decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(500).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


def main() -> int:
    for host in HOSTS:
        print(f"\n===== {host} =====")
        for name, tmpl in PROBES:
            url = tmpl.format(h=host)
            status, body = probe(url)
            head = " ".join(body[:220].split())
            print(f"[{name:9s}] {status}  {head}")
            if status == 200 and name in ("subpages", "pageinfo"):
                try:
                    d = json.loads(body if len(body) > 10 else "{}")
                    print(f"            keys={list(d)[:8]}")
                except Exception:
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
