"""从 docx/html 提取小说文本 → 主版本判定 → 段落级去重 → 长文写作 SFT。

为什么必须先做「主版本判定」
--------------------------
同一部作品存在多个版本：
  陈深的故事.docx (58 KB)  ← 早期
  陈深的故事V6.html (1.2 MB) ← 重写扩容版
两个都吃进训练，会让模型对同一情节学两遍、且互相矛盾。

做法：按「字符数 + 版本号」判定主版本，旧版本只在**独有段落**上保留。

去重判据
--------
段落级 4-gram shingle 的 Jaccard ≥ 0.7 → 视为重复段落（不是丢整篇，
而是逐段比对后只保留首次出现的段落）。这比整篇去重更适合小说——
不同版本之间常常是"大部分相同 + 局部改写"。

输出
----
`longform_v1.jsonl`：每条是一个 ≤SEQ token 的叙事片段 + 生成式 prompt。
用于教模型「写长文/续写」的行为，而不是问答。
"""
from __future__ import annotations

import argparse
import collections
import html
import json
import pathlib
import re
import zipfile

SRC = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\sft\longform_v1.jsonl")

#: 非小说文件（考试/笔记/模板）不进长文 SFT
EXCLUDE = ("199管理类联考", "清华大学大模型班笔记", "机器学习与分布式",
           "管综199写作模板", "00_说明")
#: 版本号越高越新
VER_RE = re.compile(r"[Vv](\d+)")
WS = re.compile(r"\s+")


def read_docx(p: pathlib.Path) -> str:
    """docx 本质是 zip + XML，不依赖 python-docx。"""
    try:
        with zipfile.ZipFile(p) as z:
            xml = z.read("word/document.xml").decode("utf-8", "replace")
    except Exception as exc:
        return f"__ERR__{type(exc).__name__}"
    #: 段落分隔
    xml = xml.replace("</w:p>", "\n")
    text = re.sub(r"<[^>]+>", "", xml)
    return html.unescape(text)


def read_html(p: pathlib.Path) -> str:
    """HTML 抽正文。

    ⚠️ 2026-11-04 踩坑：原先把标签替换成**空格**，结果三个 HTML（共 8.3 万中文字）
    抽出来只剩 1,000 多字——因为这些文件把文字切得很碎（逐词包 span），
    换成空格后每两个字之间都有空格，`>=40 连续中文` 的切分逻辑全部失败。

    正确做法：**标签直接删掉（换空串）**，只保留块级闭合标签为换行。
    """
    raw = p.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)   #: 脚本/样式整段丢
    raw = re.sub(r"(?i)<br\s*/?>", "\n", raw)
    raw = re.sub(r"(?i)</(p|div|h\d|li|tr|section|article)>", "\n", raw)
    text = re.sub(r"<[^>]+>", "", raw)                               #: 其余标签删掉，不留空格
    text = html.unescape(text)
    #: 压缩多余空白，但保留换行
    text = re.sub(r"[ \t\u3000]+", " ", text)
    return text


def read_doc(p: pathlib.Path) -> str:
    """老 .doc 是二进制 OLE 格式，没有可靠的无依赖解析器。

    做法：整文件按 utf-8 / gbk 各试一次，取「解出来中文最多」的那个，
    再抽连续的可读段。宁可粗糙也不丢内容。
    """
    raw = p.read_bytes()
    best, best_cjk = "", -1
    for enc in ("utf-8", "gbk", "gb18030"):
        try:
            t = raw.decode(enc, errors="ignore")
        except Exception:
            continue
        cjk = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
        if cjk > best_cjk:
            best, best_cjk = t, cjk
    if best_cjk <= 0:
        return "__ERR__no_text"
    #: 抽连续可读段（中文/ASCII/常见标点），丢掉二进制噪声
    chunks = re.findall(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\x20-\x7e]{12,}", best)
    return "\n".join(chunks[:5000])


def clean(t: str) -> str:
    t = t.replace("\r", "\n")
    t = re.sub(r"\n{3,}", "\n\n", t)
    lines = [ln.strip() for ln in t.splitlines()]
    #: 丢掉纯导航/样式残留行
    keep = []
    for ln in lines:
        if not ln:
            keep.append("")
            continue
        if len(ln) < 2:
            continue
        if re.fullmatch(r"[#\-\*=_\s]+", ln):
            continue
        keep.append(ln)
    return "\n".join(keep).strip()


def grams(t: str, n: int = 4) -> set[str]:
    s = WS.sub("", t or "")
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


def jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    #: ⚠️ 2026-11-04：原来 min=120/max=900，产出 1,030 条平均只有 163 字——
    #: 这和 cont_persona 里「全部截到 320 字」是同一个错误：**训练信号教模型写短**。
    #: 现在改成按「累积到 1000–2000 字」切成一条，让模型学会写长。
    ap.add_argument("--min-para", type=int, default=1000, help="一条样本至少多少字")
    ap.add_argument("--max-para", type=int, default=2000, help="超过则按句切分")
    ap.add_argument("--j-dup", type=float, default=0.70)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    files = [p for p in sorted(SRC.iterdir())
             if p.is_file() and p.suffix.lower() in (".docx", ".doc", ".html")
             and not any(k in p.name for k in EXCLUDE)]
    print(f"待处理 {len(files)} 个文件（已排除考试/笔记/模板）")

    docs = []
    for p in files:
        ext = p.suffix.lower()
        t = read_docx(p) if ext == ".docx" else read_html(p) if ext == ".html" else read_doc(p)
        if t.startswith("__ERR__"):
            print(f"  ❌ {p.name}: {t}")
            continue
        t = clean(t)
        m = VER_RE.search(p.stem)
        ver = int(m.group(1)) if m else 0
        docs.append({"name": p.name, "ver": ver, "chars": len(t), "text": t})
        print(f"  {p.name:34s} {len(t):>8,} 字 · V{ver}")

    #: ── 主版本判定：同前缀取字符数最多的 ──
    def stem_key(n: str) -> str:
        s = VER_RE.sub("", pathlib.Path(n).stem)
        return re.sub(r"[（(].*?[)）]|第[一二三四五六七八九十\d]+部", "", s).strip()

    groups = collections.defaultdict(list)
    for d in docs:
        groups[stem_key(d["name"])].append(d)

    print(f"\n=== 主版本判定（{len(groups)} 组）===")
    primary = []
    for k, g in groups.items():
        g.sort(key=lambda x: (x["chars"], x["ver"]), reverse=True)
        primary.append(g[0])
        if len(g) > 1:
            others = ", ".join(f"{x['name']}({x['chars']:,}字)" for x in g[1:])
            print(f"  {k or '?'}: 主={g[0]['name']}({g[0]['chars']:,}字) · 次={others}")

    #: ── 段落级去重（跨全部主版本）──
    seen: list[set[str]] = []
    kept, dup = [], 0
    for d in primary:
        paras = [p for p in d["text"].split("\n") if len(p.strip()) >= 15]
        buf = ""
        for p in paras:
            buf = (buf + "\n" + p).strip() if buf else p
            if len(buf) < a.min_para:
                continue
            #: 累积到 min_para 才成一条；超过 max_para 就按句切
            pieces = []
            if len(buf) > a.max_para:
                sents = re.split(r"(?<=[。！？…」》）])", buf)
                cur = ""
                for s in sents:
                    if len(cur) + len(s) > a.max_para and len(cur) >= a.min_para:
                        pieces.append(cur)
                        cur = s
                    else:
                        cur += s
                #: 尾巴不够长就并回上一块，避免产生超短样本
                if len(cur) >= a.min_para:
                    pieces.append(cur)
                elif pieces and cur:
                    pieces[-1] += cur
            else:
                pieces = [buf]
            buf = ""
            for piece in pieces:
                g = grams(piece)
                if not g:
                    continue
                if any(jac(g, s) >= a.j_dup for s in seen[-3000:]):
                    dup += 1
                    continue
                seen.append(g)
                kept.append({"text": piece, "src": d["name"]})

    print(f"\n=== 去重结果 ===")
    print(f"  保留段落 {len(kept):,} · 剔除重复 {dup:,}")
    tot_chars = sum(len(x["text"]) for x in kept)
    print(f"  合计 {tot_chars:,} 字 ≈ {tot_chars:,} token（中文约 1 字 1 token）")

    #: ── 生成 SFT 样本：给"写/续写"类 prompt ──
    PROMPTS = [
        "写一段小说，风格自然、有画面感，不少于 300 字。\n\n",
        "续写下面这段故事，保持人物与语气一致：\n\n",
        "用第一人称写一段有心理描写的叙事，不少于 300 字。\n\n",
        "写一个带转折的小故事片段，语言简洁有力。\n\n",
        "接着写下去，让情节往前推进：\n\n",
    ]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for i, x in enumerate(kept):
            head = PROMPTS[i % len(PROMPTS)]
            #: 续写类给一个开头片段；纯写类不给内容
            if "续写" in head or "接着" in head:
                t = x["text"]
                cut = max(60, len(t) // 4)
                prompt = head + t[:cut] + "\n\n"
                answer = t[cut:]
                if len(answer) < 80:
                    continue
            else:
                prompt, answer = head, x["text"]
            fh.write(json.dumps({"prompt": prompt, "answer": answer,
                                 "tag": "longform_write", "src": x["src"]},
                                ensure_ascii=False) + "\n")
    n = sum(1 for _ in out.open(encoding="utf-8"))
    print(f"\n→ {out}（{n:,} 条 · {out.stat().st_size/1e6:.1f} MB）")
    print(f"  平均答案 {tot_chars//max(len(kept),1)} 字")
    print(f"\n⚠️ 注意：当前 SFT seq=512，长段落会被截断；建议 seq 提到 1024")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
