"""探 LibreTexts 的层级结构 + phys 主机是否只能走 HTML。

输出：chem 的 8 个书架 → 各自子页数；phys 的 HTML 是否可抓（状态码 + 标题）。
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}


def get(url: str, nbytes: int = 200_000) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=40) as f:
            return f.status, f.read(nbytes)
    except urllib.error.HTTPError as e:
        return e.code, e.read(500)
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}".encode()


def api_subpages(host: str, path: str) -> list[dict]:
    url = f"https://{host}/@api/deki/pages/={path}/subpages?dream.out.format=json"
    st, body = get(url)
    if st != 200:
        print(f"  ! subpages {path} -> {st}")
        return []
    try:
        d = json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return []
    subs = d.get("page.subpage") or []
    if isinstance(subs, dict):
        subs = [subs]
    return subs


def main() -> int:
    print("== chem Bookshelves 子页 ==")
    subs = api_subpages("chem.libretexts.org", "Bookshelves")
    for s in subs:
        print("  ", s.get("@id"), s.get("@title") or s.get("uri.ui"))

    print("\n== chem 每个书架的书数（深一层）==")
    for s in subs:
        title = (s.get("@title") or "").strip()
        deeper = api_subpages("chem.libretexts.org", f"Bookshelves/{title}")
        print(f"  {title:<40} {len(deeper)} 本")

    print("\n== chem 一本书的章节（深两层）==")
    for s in subs:
        title = (s.get("@title") or "").strip()
        books = api_subpages("chem.libretexts.org", f"Bookshelves/{title}")
        if books:
            b = books[0]
            btitle = (b.get("@title") or "").strip()
            chaps = api_subpages("chem.libretexts.org", f"Bookshelves/{title}/{btitle}")
            print(f"  {btitle}: {len(chaps)} 章 → 前 3: {[c.get('@title') for c in chaps[:3]]}")
            break

    print("\n== phys 主机 ==")
    for path in ("Bookshelves", "Bookshelves/University_Physics"):
        url = f"https://phys.libretexts.org/{path}"
        st, body = get(url, 4000)
        text = body.decode("utf-8", "replace")
        m = re.search(r"<title>(.*?)</title>", text, re.S)
        print(f"  HTML {path:<32} {st}  title={m.group(1).strip()[:60] if m else '-'}")
        st2, body2 = get(
            f"https://phys.libretexts.org/@api/deki/pages/={path}/subpages?dream.out.format=json", 500)
        print(f"  API  {path:<32} {st2}  {body2[:80]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
