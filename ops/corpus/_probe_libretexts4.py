"""第四条探针：把 LibreTexts 两个主机的「取正文」路径确定下来。

chem：走 deki API（书 → 章 → contents），量一章的纯文本长度。
phys：API 403，只能 HTML；确认正文容器 xpath 与章节目录链接怎么找。
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}


def get(url: str, nbytes: int = 800_000) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=60) as f:
            return f.status, f.read(nbytes)
    except urllib.error.HTTPError as e:
        return e.code, e.read(300)
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}".encode()


def api(url: str) -> dict:
    st, body = get(url)
    if st != 200:
        return {"_status": st}
    try:
        return json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return {"_status": st, "_bad": True}


def html_text(html: bytes) -> tuple[str, str]:
    """返回 (正文纯文本, 命中的容器 xpath)。"""
    import lxml.html as LH  # noqa: PLC0415

    doc = LH.fromstring(html.decode("utf-8", "replace"))
    for xp in ('//div[@id="elm-main-content"]', '//div[@id="content"]', '//main',
               '//article', '//div[contains(@class,"mt-content-container")]'):
        hit = doc.xpath(xp)
        if hit:
            txt = " ".join(hit[0].text_content().split())
            if len(txt) > 500:
                return txt, xp
    body = doc.find("body")
    txt = " ".join(body.text_content().split()) if body is not None else ""
    return txt, "body"


def main() -> int:
    # ---------- chem：书 → 章 → 正文
    host = "chem.libretexts.org"
    book_id = "64001"  # Beginning Chemistry (Ball)
    subs = api(f"https://{host}/@api/deki/pages/{book_id}/subpages?dream.out.format=json")
    chapters = subs.get("page.subpage") or []
    if isinstance(chapters, dict):
        chapters = [chapters]
    print(f"chem 书 {book_id} 子页 {len(chapters)} 个")
    for c in chapters[:5]:
        print("   ", c.get("@id"), (c.get("uri.ui") or "")[-70:])
    if chapters:
        cid = chapters[0]["@id"]
        st, body = get(f"https://{host}/@api/deki/pages/{cid}/contents?dream.out.format=json")
        print(f"  章 {cid} contents -> {st}")
        if st == 200:
            d = json.loads(body.decode("utf-8", "replace"))
            html = "".join(d.get("body") or [])
            txt, xp = html_text(html.encode("utf-8"))
            print(f"  html {len(html)} 字 → 纯文本 {len(txt)} 字  (容器 {xp})")
            print(f"  head: {txt[:100]!r}")

    # ---------- phys：HTML
    print("\nphys HTML")
    url = "https://phys.libretexts.org/Bookshelves/University_Physics/University_Physics_(OpenStax)"
    st, body = get(url)
    print(f"  {st} {len(body)} bytes")
    if st == 200:
        txt, xp = html_text(body)
        print(f"  正文 {len(txt)} 字 容器={xp}")
        print(f"  head: {txt[:100]!r}")
        import lxml.html as LH  # noqa: PLC0415

        doc = LH.fromstring(body.decode("utf-8", "replace"))
        links = doc.xpath('//a/@href')
        pages = sorted({re.sub(r"#.*$", "", h) for h in links
                        if h.startswith("/Bookshelves/University_Physics/University_Physics_")})
        print(f"  本书内部链接 {len(pages)} 条，例: {pages[:3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
