#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""抓 LibreTexts 的化学/物理开源教材（英文，CC BY-NC-SA 4.0），落成纯文本。

为什么挑它
----------
corpus-v20 里化学 **0 token**、物理 0.023B，中文侧天花板又只有 0.033B（中文维基把所有
化学/物理条目筛完就这么多），E 盘 1741 本书里化学教材 **一本都没有**。唯一能白拿、有成体系
大学教材、还是数字原生（不用 OCR）的来源就是 LibreTexts：化学 139 本、物理上百本。

两个主机的接口不一样（探针实测，别再猜）
----------------------------------------
* `chem.libretexts.org`：MindTouch/deki **API 可用**，且只能按 id 走——
  `@api/deki/pages/<id>/subpages?dream.out.format=json`、`@api/deki/pages/<id>/contents?dream.out.format=json`。
  踩过的坑：`@api/deki/pages/=Bookshelves/<标题>/subpages` 这种按路径的写法会**永远返回 Bookshelves
  自己的 8 个子页**（看起来像"每个书架都只有 8 本书"），必须先用 pageinfo 拿 id 再按 id 递归。
  另外 `@api/deki/pages/<id>/pdf` 会返回 **429**（限流），PDF 那条路不通，只能逐页取 contents。
* `phys.libretexts.org`：API 一律 **403 missing required token**，只能抓 HTML；
  正文用 xpath 依次试 `//div[@id="elm-main-content"]` 等容器。

用法
----
    # 先看目录规模（不发大请求）
    python ops/corpus/_libretexts_pull.py --list --host chem

    # 试抓：化学前 2 本书，每本最多 30 页
    python ops/corpus/_libretexts_pull.py --host chem --limit-books 2 --limit-pages 30 \
        --out D:\_libretexts

    # 正式抓（可断点续跑：state.json 里 done 的书会跳过）
    python ops/corpus/_libretexts_pull.py --host chem --out D:\_libretexts --sleep 0.4

产物
----
    <out>/txt/chem/<slug>.txt    一本书一个纯文本（带来源 URL 与授权头）
    <out>/index.jsonl            每本一行：host/slug/title/pages/chars/url/license
    <out>/state.json             断点（done 的书不再抓）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0; +local)"}
LICENSE = "CC BY-NC-SA 4.0"
API = "https://{host}/@api/deki/pages/{pid}/{what}?dream.out.format=json"

# 物理侧的正文容器，按经验顺序试
PHYS_XPATHS = (
    '//div[@id="elm-main-content"]',
    '//div[contains(@class,"mt-content-container")]',
    '//main',
    '//article',
    '//div[@id="content"]',
)


# ---------------------------------------------------------------- HTTP


class Fetch:
    def __init__(self, sleep: float = 0.4, retries: int = 4):
        self.sleep = sleep
        self.retries = retries
        self.n = 0

    def get(self, url: str, nbytes: int = 4_000_000) -> tuple[int, bytes]:
        last = (0, b"")
        for attempt in range(self.retries):
            req = urllib.request.Request(url, headers=UA)
            try:
                with urllib.request.urlopen(req, timeout=90) as f:
                    data = f.read(nbytes)
                self.n += 1
                time.sleep(self.sleep)
                return f.status, data
            except urllib.error.HTTPError as e:
                last = (e.code, e.read(400))
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return last
            except Exception as e:  # noqa: BLE001
                last = (-1, f"{type(e).__name__}: {e}".encode())
                time.sleep(1.5 * (attempt + 1))
        return last


def json_of(f: Fetch, url: str) -> dict:
    st, body = f.get(url)
    if st != 200:
        return {"_status": st}
    try:
        return json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return {"_status": st, "_bad": True}


# ---------------------------------------------------------------- chem（deki API）


def deki_subpages(f: Fetch, host: str, pid: str | int) -> list[dict]:
    d = json_of(f, API.format(host=host, pid=pid, what="subpages"))
    subs = d.get("page.subpage") or []
    if isinstance(subs, dict):
        subs = [subs]
    return [s for s in subs if str(s.get("uri.ui", "")).startswith("https://" + host)]


def deki_pageinfo(f: Fetch, host: str, path: str) -> dict:
    url = f"https://{host}/@api/deki/pages/={path}?dream.out.format=json"
    return json_of(f, url)


def deki_text(f: Fetch, host: str, pid: str | int) -> tuple[str, str]:
    """返回 (标题, 纯文本)。contents 的 body 是 [html 字符串, {"#text": ...}] 混排。"""
    d = json_of(f, API.format(host=host, pid=pid, what="contents"))
    if d.get("_status"):
        return "", ""
    parts: list[str] = []
    for item in d.get("body") or []:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            txt = item.get("#text") or ""
            if isinstance(txt, str):
                parts.append(txt)
    html = " ".join(parts)
    return d.get("@title") or "", html_to_text(html)


def html_to_text(html: str) -> str:
    """HTML → 纯文本。优先 lxml（保留段落换行），没有就退正则。"""
    if not html:
        return ""
    try:
        import lxml.html as LH  # noqa: PLC0415

        doc = LH.fromstring(html)
        for bad in doc.xpath("//script|//style|//nav|//footer"):
            bad.getparent().remove(bad)
        # 块级元素前后加换行，避免段落黏成一坨
        for el in doc.iter():
            if el.tag in ("p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br"):
                el.tail = ("\n" if el.tail is None else "\n" + el.tail)
        txt = doc.text_content()
    except Exception:  # noqa: BLE001
        txt = re.sub(r"<[^>]+>", " ", html)
    txt = re.sub(r"[ \t\u00a0]+", " ", txt)
    txt = re.sub(r"\n\s*\n\s*\n+", "\n\n", txt)
    return txt.strip()


def chem_book(f: Fetch, host: str, book: dict, limit_pages: int) -> tuple[str, str, int]:
    """递归收集一本书的所有子页正文。返回 (标题, 文本, 页数)。"""
    title = (book.get("uri.ui") or "").rstrip("/").split("/")[-1]
    body: list[str] = []
    pages = 0
    # 广度优先：书 → 章 → 节；顺序保持 API 返回顺序（就是书里的顺序）
    queue: list[dict] = [book]
    seen: set[str] = set()
    while queue:
        node = queue.pop(0)
        pid = str(node.get("@id"))
        if pid in seen:
            continue
        seen.add(pid)
        t, txt = deki_text(f, host, pid)
        if txt and len(txt) > 40:
            head = t or (node.get("uri.ui") or "").rstrip("/").split("/")[-1]
            body.append(f"\n\n## {head}\n\n{txt}")
            pages += 1
            if limit_pages and pages >= limit_pages:
                break
        queue.extend(deki_subpages(f, host, pid))
    return title, "".join(body), pages


def list_chem(f: Fetch, host: str) -> list[dict]:
    root = deki_pageinfo(f, host, "Bookshelves")
    if root.get("_status"):
        raise SystemExit(f"拿不到 {host} 的 Bookshelves id：{root}")
    books: list[dict] = []
    for shelf in deki_subpages(f, host, root["@id"]):
        for book in deki_subpages(f, host, shelf["@id"]):
            books.append({**book, "_shelf": shelf.get("uri.ui")})
    return books


# ---------------------------------------------------------------- phys（HTML）


def _book_paths(html: str, host: str) -> list[str]:
    """从 HTML 里抽出 `/Bookshelves/...` 的**路径**（phys 的链接是绝对 URL，别只匹配 href="/…"）。"""
    out: list[str] = []
    for raw in re.findall(r'''href=["']([^"']+)["']''', html):
        u = urllib.parse.urlparse(raw)
        if u.netloc and u.netloc != host:
            continue
        p = u.path
        if p.startswith("/Bookshelves/"):
            out.append(re.sub(r"/+$", "", p))
    return out


def phys_books(f: Fetch, host: str) -> list[dict]:
    """phys 主机没有 API（一律 403 missing token），只能从 HTML 走两层：
    `/Bookshelves` → 各书架 → 书。踩过的坑：那一页只列**书架**，书在第三层。"""
    st, body = f.get(f"https://{host}/Bookshelves")
    if st != 200:
        return []
    shelves = sorted({p for p in _book_paths(body.decode("utf-8", "replace"), host)
                      if len([s for s in p.split("/") if s]) == 2})
    print(f"  书架 {len(shelves)} 个", flush=True)
    out: dict[str, dict] = {}
    for sh in shelves:
        st2, b2 = f.get(f"https://{host}{sh}")
        if st2 != 200:
            continue
        for p in _book_paths(b2.decode("utf-8", "replace"), host):
            if p.startswith(sh + "/") and len([s for s in p.split("/") if s]) == 3:
                out[p] = {"path": p, "_shelf": sh}
    return list(out.values())


def phys_book(f: Fetch, host: str, book: dict, limit_pages: int) -> tuple[str, str, int]:
    path = book["path"]
    st, body = f.get(f"https://{host}{path}")
    if st != 200:
        return path, "", 0
    html = body.decode("utf-8", "replace")
    title = path.rstrip("/").split("/")[-1].replace("_", " ")
    pages_url = {path}
    for h in _book_paths(html, host):
        if h.startswith(path + "/"):
            pages_url.add(h)
    ordered = [path] + sorted(pages_url - {path})
    if limit_pages:
        ordered = ordered[:limit_pages]
    body_parts: list[str] = []
    pages = 0
    for i, rel in enumerate(ordered):
        if i == 0:
            page_html, page_title = html, title
        else:
            st2, b2 = f.get(f"https://{host}{rel}")
            if st2 != 200:
                continue
            page_html = b2.decode("utf-8", "replace")
            page_title = rel.rstrip("/").split("/")[-1].replace("_", " ")
        txt = _phys_text(page_html)
        if txt and len(txt) > 40:
            body_parts.append(f"\n\n## {page_title}\n\n{txt}")
            pages += 1
    return title, "".join(body_parts), pages


def _phys_text(html: str) -> str:
    try:
        import lxml.html as LH  # noqa: PLC0415

        doc = LH.fromstring(html)
        for xp in PHYS_XPATHS:
            hit = doc.xpath(xp)
            if hit:
                for bad in hit[0].xpath(".//script|.//style|.//nav"):
                    bad.getparent().remove(bad)
                txt = " ".join(hit[0].text_content().split())
                if len(txt) > 200:
                    return txt
    except Exception:  # noqa: BLE001
        pass
    return ""


# ---------------------------------------------------------------- 主流程


def slug_of(s: str) -> str:
    s = urllib.parse.unquote(s).rstrip("/").split("/")[-1]
    s = re.sub(r"[^0-9A-Za-z_.\-()]+", "_", s)
    return s[:120] or "page"


def main() -> int:
    ap = argparse.ArgumentParser(description="抓 LibreTexts 化学/物理教材 → 纯文本")
    ap.add_argument("--host", default="chem", choices=["chem", "phys", "both"])
    ap.add_argument("--out", default=r"D:\_libretexts")
    ap.add_argument("--list", action="store_true", help="只列书目，不抓正文")
    ap.add_argument("--limit-books", type=int, default=0)
    ap.add_argument("--limit-pages", type=int, default=0, help="每本最多抓多少页（0=不限）")
    ap.add_argument("--sleep", type=float, default=0.4)
    ap.add_argument("--shard", type=int, default=0, help="第几份（0-based），配合 --of 多进程分摊")
    ap.add_argument("--of", type=int, default=1, help="总共分几份")
    args = ap.parse_args()

    hosts = ["chem.libretexts.org", "phys.libretexts.org"] if args.host == "both" \
        else [f"{args.host}.libretexts.org"]
    outp = Path(args.out)
    (outp / "txt").mkdir(parents=True, exist_ok=True)
    f = Fetch(sleep=args.sleep)
    # 多进程分摊时各写各的 state，避免互相覆盖
    state_p = outp / (f"state_{args.shard}.json" if args.of > 1 else "state.json")
    state: dict = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {}

    for host in hosts:
        kind = host.split(".")[0]
        print(f"\n===== {host} =====", flush=True)
        if kind == "chem":
            books = list_chem(f, host)
        else:
            books = phys_books(f, host)
        print(f"书目 {len(books)} 本（请求 {f.n} 次）", flush=True)
        for b in books[:20]:
            print("  ", (b.get("uri.ui") or b.get("path")))
        if args.list:
            continue
        if args.limit_books:
            books = books[:args.limit_books]
        if args.of > 1:
            books = [b for i, b in enumerate(books) if i % args.of == args.shard]
            print(f"  本进程分到 {len(books)} 本（{args.shard}/{args.of}）", flush=True)
        (outp / "txt" / kind).mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(books, 1):
            key = f"{kind}:{(b.get('uri.ui') or b.get('path'))}"
            if state.get(key, {}).get("status") == "done":
                continue
            try:
                if kind == "chem":
                    title, text, pages = chem_book(f, host, b, args.limit_pages)
                else:
                    title, text, pages = phys_book(f, host, b, args.limit_pages)
            except Exception as e:  # noqa: BLE001
                print(f"  [{i}/{len(books)}] 失败 {key}: {type(e).__name__}: {e}", flush=True)
                state[key] = {"status": "error", "err": f"{type(e).__name__}: {e}"}
                state_p.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
                continue
            slug = slug_of(b.get("uri.ui") or b.get("path"))
            if pages == 0 or len(text) < 1000:
                print(f"  [{i}/{len(books)}] 空 {slug}", flush=True)
                state[key] = {"status": "empty", "pages": pages, "chars": len(text)}
                continue
            hdr = (f"# {title}\n\nsource: {host}{(b.get('uri.ui') or b.get('path'))}\n"
                   f"license: {LICENSE}\n\n")
            (outp / "txt" / kind / f"{slug}.txt").write_text(hdr + text, encoding="utf-8")
            rec = {"host": host, "slug": slug, "title": title, "pages": pages,
                   "chars": len(text), "url": (b.get("uri.ui") or b.get("path")), "license": LICENSE}
            with open(outp / "index.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            state[key] = {"status": "done", **{k: rec[k] for k in ("pages", "chars")}}
            state_p.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  [{i}/{len(books)}] {slug}: {pages} 页 / {len(text):,} 字", flush=True)
    print(f"\n请求总数 {f.n}；产物 {outp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
