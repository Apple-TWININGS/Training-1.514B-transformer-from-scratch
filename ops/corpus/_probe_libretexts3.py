"""第三条探针：按 id 走 deki API + PDF 导出；phys 走 HTML 解析。

要确定：
1. chem 的每个书架下面到底有几本书（按 @id 递归）；
2. `@api/deki/pages/<id>/pdf` 能不能导出整本书（状态码 + Content-Type）；
3. phys 的 HTML 正文能不能用 lxml 精确抓出来（给出正文字符数）。
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}


def get(url: str, nbytes: int = 300_000) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=60) as f:
            data = f.read(nbytes)
            return f.status, f.headers.get("Content-Type", "?"), data
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", "?") if e.headers else "?", e.read(300)
    except Exception as e:  # noqa: BLE001
        return -1, "?", f"{type(e).__name__}: {e}".encode()


def api_json(url: str) -> dict:
    st, ct, body = get(url)
    if st != 200:
        return {"_status": st}
    try:
        return json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return {"_status": st, "_bad": True}


def subpages_by_id(host: str, pid: str | int) -> list[dict]:
    url = f"https://{host}/@api/deki/pages/{pid}/subpages?dream.out.format=json"
    d = api_json(url)
    subs = d.get("page.subpage") or []
    if isinstance(subs, dict):
        subs = [subs]
    return subs


def label(sp: dict) -> str:
    return (sp.get("uri.ui") or "").replace("https://", "") or str(sp.get("@id"))


def main() -> int:
    host = "chem.libretexts.org"
    root = api_json(f"https://{host}/@api/deki/pages/=Bookshelves?dream.out.format=json")
    print("root id:", root.get("@id"), "status", root.get("_status"))
    shelves = subpages_by_id(host, root["@id"])
    print(f"书架数 {len(shelves)}")
    total_books = 0
    for sh in shelves:
        books = subpages_by_id(host, sh["@id"])
        total_books += len(books)
        print(f"  {label(sh):<60} {len(books)} 本")
        if books:
            b = books[0]
            # 书名常见在 @title 或 uri.ui 最后一段
            print(f"      例: id={b.get('@id')} {label(b)}")
    print("书总数", total_books)

    # PDF 导出测一本书
    if total_books:
        sh0 = shelves[0]
        b0 = subpages_by_id(host, sh0["@id"])[0]
        bid = b0["@id"]
        for suffix in (f"/@api/deki/pages/{bid}/pdf", f"/@api/deki/pages/{bid}/contents"):
            st, ct, body = get(f"https://{host}{suffix}", 2000)
            print(f"  {suffix} -> {st} {ct} head={body[:60]!r}")

    # phys 走 HTML
    url = "https://phys.libretexts.org/Bookshelves/University_Physics"
    st, ct, body = get(url, 400_000)
    print(f"\nphys HTML {st} {ct} {len(body)} bytes")
    try:
        import lxml.html as LH  # noqa: PLC0415

        doc = LH.fromstring(body.decode("utf-8", "replace"))
        cand = doc.cssselect("#elm-main-content") or doc.cssselect("main") or doc.cssselect("article")
        print("  cssselect 容器:", [c.tag for c in cand[:3]])
        if cand:
            txt = " ".join(cand[0].text_content().split())
            print(f"  正文 {len(txt)} 字  head={txt[:120]!r}")
        links = [a.get("href") for a in doc.iter("a") if a.get("href") and "/Bookshelves/" in a.get("href")]
        uniq = sorted({urllib.parse.urlparse(h).path for h in links})
        books = [p for p in uniq if p.count("/") == 3]
        print(f"  书目候选链接 {len(uniq)} 个，首层书 {len(books)} 本，例: {books[:3]}")
    except ImportError as e:
        print("  ! lxml 不可用:", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
