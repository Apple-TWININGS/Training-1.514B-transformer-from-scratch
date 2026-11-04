"""抓财政部会计司（kjs.mof.gov.cn）的准则与通知全文（UTF-8 静态站，不用逆向 JS）。

站点特征
--------
· 编码 UTF-8，直接 HTTP 就能拿
· 文章形如 `./gongzuotongzhi/202610/t20261012_4002610.htm`
· 附件是相对路径的 `.pdf/.doc/.docx`

抓什么
------
按栏目把文章页和附件都拉下来：
  gongzuotongzhi  工作通知（含准则征求意见、实施问答）
  zhengcefabu     政策发布（502 时跳过）
  kjzydd          会计职业道德

    py _crawl_mof.py --out D:\_work\mof
"""
from __future__ import annotations

import argparse
import pathlib
import re
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
BASE = "http://kjs.mof.gov.cn/"
SECTIONS = ["gongzuotongzhi/", "zhengcefabu/", "kjzydd/"]
ART = re.compile(r'href=["\'](\.?/?[^"\']*t\d{8}_\d+\.htm)["\'][^>]*>([^<]{4,80})<')
ATT = re.compile(r'href=["\']([^"\']+\.(?:pdf|doc|docx|zip|xls|xlsx))["\']', re.I)


def get(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=25) as r:
        raw = r.read()
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", "", html)
    html = re.sub(r"(?i)</(p|div|br|li|h\d|tr)>", "\n", html)
    html = re.sub(r"(?s)<[^>]+>", "", html)
    html = html.replace("&nbsp;", " ").replace("&amp;", "&")
    return re.sub(r"\n{3,}", "\n\n", html).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\_work\mof")
    ap.add_argument("--max-pages", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=0.6)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for sec in SECTIONS:
        d = out / sec.strip("/")
        d.mkdir(parents=True, exist_ok=True)
        arts: list[tuple[str, str]] = []
        for p in range(1, a.max_pages + 1):
            url = urllib.parse.urljoin(BASE, sec) + ("" if p == 1 else f"index_{p}.htm")
            try:
                html = get(url)
            except Exception as exc:
                print(f"  列表 {url} 失败 {type(exc).__name__}")
                break
            found = ART.findall(html)
            if not found:
                #: 首页可能是 /gongzuotongzhi/index.htm
                try:
                    html = get(urllib.parse.urljoin(BASE, sec + "index.htm"))
                    found = ART.findall(html)
                except Exception:
                    pass
            if not found:
                break
            arts += found
            time.sleep(a.sleep)
        seen, uniq = set(), []
        for h, t in arts:
            u = urllib.parse.urljoin(BASE + sec, h)
            if u not in seen:
                seen.add(u)
                uniq.append((u, t.strip()))
        print(f"[{sec}] {len(uniq)} 篇", flush=True)

        for i, (u, title) in enumerate(uniq, 1):
            fn = d / (re.sub(r'[\\/:*?"<>|]', "_", title)[:80] + ".txt")
            if fn.exists():
                total += 1
                continue
            try:
                html = get(u)
            except Exception:
                continue
            body = strip_html(html)
            atts = [urllib.parse.urljoin(u, x) for x in ATT.findall(html)]
            if len(body) < 150 and not atts:
                continue
            txt = f"# {title}\n\n来源：{u}\n"
            if atts:
                txt += "\n附件：\n" + "\n".join(f"- {x}" for x in atts[:10]) + "\n"
            txt += f"\n{body}"
            fn.write_text(txt, encoding="utf-8")
            total += 1
            if i % 15 == 0:
                print(f"  {sec} {i}/{len(uniq)}", flush=True)
            time.sleep(a.sleep)

    #: 统计
    files = list(out.rglob("*.txt"))
    chars = sum(len(re.sub(r"\s+", "", f.read_text(encoding="utf-8", errors="replace"))) for f in files)
    print(f"\n共 {len(files)} 篇 · {chars:,} 字 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
