# -*- coding: utf-8 -*-
"""按文档清洗已 tokenize 的 .bin 分片：丢噪声文档 → 去重 → 重编码（2026-11-24）。

为什么会有这个：逐桶抽样发现
- mnbvc_clean 52% 的文档带「添加到收藏/邀请加入圈子/加群」论坛套话
- novel 93% 带书站 URL / 免责声明 / 星号分隔
- annual_report 混进「提取版本日期…请勿下载早期淘汰版」的日志行，还有手机号
- zh_web 约 8% 广告/转载

规则（文档级，命中即整篇丢；不脱敏、不拼接）
1. 隐私：手机号 / 18 位身份证 / 邮箱 / QQ/微信「加我」
2. 广告/论坛套话：下载、关注公众号、扫码、加群/加微信、免费领取、免责声明、转自、投稿、
   收藏/邀请加入圈子/注册时间/最后登录
3. 链接过多（>3 个 URL）
4. HTML 标签残留（>2 个）
5. 中文占比 < 0.3（只对中文桶启用；英文桶用 --no-cjk 关掉）
6. 重复字符（同一字符连续 > 40）
7. 过短（<50 字）或过长（>8000 字）
8. 去重：前 300 字 sha1 相同只留第一次

用法（盒子，边跑边写新分片，最后手工换名）：
  python ops/corpus/_clean_bins.py --src /root/.../novel/novel.bin \
      --dst /root/.../novel_clean/novel-clean-000.bin --stats
  # 对多分片目录：
  python ops/corpus/_clean_bins.py --src-dir /root/.../mnbvc_clean \
      --dst-dir /root/.../mnbvc_clean_new --prefix mnbvc-clean
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import time

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
PHONE = re.compile(r"1[3-9]\d{9}")
IDC = re.compile(r"\b\d{17}[\dXx]\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL = re.compile(r"https?://|www\.|\.com/|\.cn/")
AD = re.compile(r"下载|关注公众号|扫描二维码|扫码|加微信|加群|免费领取|免责声明|转自|投稿|"
                r"添加到收藏|邀请加入圈子|注册时间|最后登录|最近访客|版权所有")
HTML = re.compile(r"</?[A-Za-z][^>]{0,40}>")
REPCHAR = re.compile(r"(.)\1{40,}")
WX = re.compile(r"[Qq][Qq]\s*[:：]?\s*\d{5,}|微信\s*[:：]?\s*[A-Za-z0-9_-]{5,}")


def keep(text: str, check_cjk: bool) -> bool:
    n = len(text)
    if n < 50 or n > 8000:
        return False
    if check_cjk and sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff") / n < 0.3:
        return False
    if PHONE.search(text) or IDC.search(text) or EMAIL.search(text) or WX.search(text):
        return False
    if AD.search(text):
        return False
    if len(URL.findall(text)) > 3 or len(HTML.findall(text)) > 2:
        return False
    if REPCHAR.search(text):
        return False
    return True


def run_file(tok, src: pathlib.Path, dst: pathlib.Path, check_cjk: bool, seen: set) -> dict:
    a = np.fromfile(src, dtype=np.uint16)
    idx = np.where(a == EOS)[0]
    st = dict(docs=0, kept=0, drop_short=0, drop_cjk=0, drop_pii=0, drop_ad=0,
              drop_url=0, drop_html=0, drop_rep=0, drop_dup=0, tokens=0)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as fo:
        start = 0
        for i in idx:
            if i <= start:
                start = i + 1
                continue
            start0 = start
            doc = tok.decode(a[start:i].tolist())
            start = i + 1
            st["docs"] += 1
            n = len(doc)
            if n < 50:
                st["drop_short"] += 1
                continue
            if n > 8000:
                #: 长文档按段落切成 ~3000 字的块，再逐块判（annual_report 这种没有 EOS 的）
                parts, buf = [], ""
                for para in doc.splitlines():
                    if len(buf) + len(para) > 3000 and len(buf) >= 300:
                        parts.append(buf); buf = ""
                    buf += para + "\n"
                if len(buf) >= 300:
                    parts.append(buf)
                doc = "\n".join(parts) if parts else ""
                if not doc:
                    st["drop_short"] += 1
                    continue
                n = len(doc)
            if check_cjk and sum(1 for ch in doc if "\u4e00" <= ch <= "\u9fff") / n < 0.3:
                st["drop_cjk"] += 1
                continue
            if PHONE.search(doc) or IDC.search(doc) or EMAIL.search(doc) or WX.search(doc):
                st["drop_pii"] += 1
                continue
            if AD.search(doc):
                st["drop_ad"] += 1
                continue
            if len(URL.findall(doc)) > 3:
                st["drop_url"] += 1
                continue
            if len(HTML.findall(doc)) > 2:
                st["drop_html"] += 1
                continue
            if REPCHAR.search(doc):
                st["drop_rep"] += 1
                continue
            h = hashlib.sha1(doc[:300].encode("utf-8")).hexdigest()
            if h in seen:
                st["drop_dup"] += 1
                continue
            seen.add(h)
            #: 原 id 直接用（不重新 encode）：解码只为做检查，落盘字节不变，省一半时间
            np.asarray(a[start0:i + 1], dtype=np.uint16).tofile(fo)
            st["kept"] += 1
            st["tokens"] += (i + 1 - start0)
    tmp.replace(dst)
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--src-dir")
    ap.add_argument("--dst-dir")
    ap.add_argument("--prefix", default="clean")
    ap.add_argument("--no-cjk", action="store_true", help="英文桶：不检查中文占比")
    ap.add_argument("--limit-files", type=int, default=0)
    a = ap.parse_args()
    tok = Tokenizer.from_file(TOK)
    check_cjk = not a.no_cjk
    seen: set[str] = set()
    t0 = time.time()
    if a.src:
        st = run_file(tok, pathlib.Path(a.src), pathlib.Path(a.dst), check_cjk, seen)
        print(f"{a.src} → {a.dst}: {st}")
        return 0
    if not (a.src_dir and a.dst_dir):
        ap.error("要么 --src/--dst，要么 --src-dir/--dst-dir")
    srcs = sorted(pathlib.Path(a.src_dir).glob("*.bin"))
    if a.limit_files:
        srcs = srcs[:a.limit_files]
    total = dict(docs=0, kept=0, tokens=0)
    for k, s in enumerate(srcs, 1):
        dst = pathlib.Path(a.dst_dir) / f"{a.prefix}-{k:04d}.bin"
        st = run_file(tok, s, dst, check_cjk, seen)
        for kk in total:
            total[kk] += st[kk]
        print(f"[{k}/{len(srcs)}] {s.name} → {dst.name}: kept {st['kept']}/{st['docs']} "
              f"({st['kept']/max(1,st['docs'])*100:.0f}%) · drop pii {st['drop_pii']} "
              f"ad {st['drop_ad']} dup {st['drop_dup']} · {time.time()-t0:.0f}s", flush=True)
    print(f"TOTAL kept {total['kept']}/{total['docs']} docs · {total['tokens']/1e9:.2f}B tok · "
          f"{time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
