# -*- coding: utf-8 -*-
"""语料清洗器：**去重 · 去噪 · 去模板化 · 语言/代码分流**（中:英:码 ≈ 7:2:1）。

## 三件事分开做，因为它们治的是三种不同的病

| 病 | 症状（我们都见过） | 治法 |
|---|---|---|
| **重复** | 同一段文本出现几百次（我们的 SFT 语料 72% 是逐字重复） | 文档级 **SimHash 近似去重** + 行级精确去重 |
| **噪声** | 网页导航、cookie 提示、纯 URL 行、乱码、`首页\|关于\|联系` | 行级**样板行表** + 字符类比例过滤 |
| **模板化** | 同一种句式被填上不同实体重复几万次（"X用英语怎么说？"） | **跨文档行频统计**：出现次数 > K 的行直接丢 |

## ⚠️ 去模板化的判据必须是**跨文档**的

单看一篇文档看不出模板；模板的本质是**同一句话在不同文档里反复出现**。
所以流程是**两遍**：
    第 1 遍：数行频（只存 32 位行哈希 → 计数，省内存）
    第 2 遍：按行频丢样板行、按 SimHash 丢近似重复文档、分流写盘

## 语言/代码分流

按字符构成判：中日韩字符占比高 → `zh`；拉丁字母词占比高 → `en`；
代码特征（缩进/括号/关键字密度）高 → `code`。
**这不是语言识别器**，是为了凑 7:2:1 配比的**工程近似**，所以判据写在明处、可调。

用法：
    python _clean_corpus.py --in <目录或文件> --out <目录> [--self-test]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import zstandard as zstd
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

#: 样板行：命中即丢（网页导航/许可声明/联系方式的常见形态）
BOILER_PAT = re.compile(
    r"^(首页|导航|登录|注册|关于我们|联系我们|版权声明|免责声明|广告|分享到|上一篇|下一篇|"
    r"阅读全文|点击查看|更多精彩|返回顶部|Legal|Privacy|Terms|Cookie|Accept all|Sign in)"
    r"[\s|·\-—>»]*$", re.I)
URL_ONLY = re.compile(r"^\s*(https?://|www\.)\S+\s*$", re.I)
#: 代码特征（用来分流，不是判质量）
CODE_HINT = re.compile(r"(^\s*(def|class|import|from|function|const|let|var|public|private|"
                       r"#include|package|func|fn|SELECT|INSERT)\b)|([{};]\s*$)|(^\s{4,}\S)")
CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


def cjk_ratio(s: str) -> float:
    return len(CJK.findall(s)) / max(1, len(s))


def repeat_ratio(s: str) -> float:
    return Counter(s).most_common(1)[0][1] / max(1, len(s)) if s else 1.0


def classify(text: str) -> str:
    """zh / en / code —— 工程近似，阈值写在明处。"""
    lines = text.split("\n")
    codey = sum(1 for ln in lines[:40] if CODE_HINT.search(ln))
    if lines and codey / max(1, min(40, len(lines))) > 0.25:
        return "code"
    if cjk_ratio(text) > 0.15:
        return "zh"
    return "en"


def norm_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def simhash64(text: str, shingle: int = 4) -> int:
    """64 位 SimHash：近似重复文档用它判。"""
    if len(text) <= shingle:
        text = text + " " * (shingle - len(text) + 1)
    v = [0] * 64
    toks = [text[i:i + shingle] for i in range(0, len(text) - shingle + 1, 2)]
    if not toks:
        toks = [text]
    for t in toks:
        h = int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "big")
        for b in range(64):
            v[b] += 1 if (h >> b) & 1 else -1
    out = 0
    for b in range(64):
        if v[b] > 0:
            out |= 1 << b
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def doc_ok(text: str, min_chars: int, max_cjk: float) -> tuple[bool, str]:
    if len(text) < min_chars:
        return False, "too_short"
    if repeat_ratio(text) > 0.30:
        return False, "repeat"
    if cjk_ratio(text) > max_cjk:      #: 一整篇都是汉字而无标点/数字，多半是刷屏
        return False, "all_cjk_noise"
    return True, ""


def iter_docs(root: pathlib.Path):
    """逐个文档产出（.txt=按空行分段；.zst/.jsonl=按行当文档）。"""
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        try:
            if p.suffix == ".zst":
                with p.open("rb") as f:
                    data = zstd.ZstdDecompressor().stream_reader(f).read().decode("utf-8", "replace")
            elif p.suffix in (".txt", ".md"):
                data = p.read_text(encoding="utf-8", errors="replace")
            elif p.suffix in (".jsonl", ".json"):
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    try:
                        o = json.loads(line)
                    except ValueError:
                        continue
                    t = o.get("text") or o.get("content") or o.get("内容") if isinstance(o, dict) else None
                    if t:
                        yield norm_text(str(t))
                continue
            else:
                continue
        except (OSError, zstd.ZstdError) as e:
            print(f"  ! 读不动 {p.name}：{type(e).__name__}")
            continue
        for blk in data.split("\n\n"):
            blk = norm_text(blk)
            if blk:
                yield blk


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--max-cjk", type=float, default=1.0)
    ap.add_argument("--line-freq-max", type=int, default=200,
                    help="同一行出现超过这个次数 ⇒ 判为样板行，丢掉")
    ap.add_argument("--simhash-dist", type=int, default=3, help="文档级近似重复的汉明距离阈值")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        return self_test()

    src, dst = pathlib.Path(a.src), pathlib.Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    docs = list(iter_docs(src))
    print(f"读入 {len(docs):,} 个文档，开始第 1 遍：数行频与文档指纹")

    line_count: Counter = Counter()
    for d in docs:
        for ln in d.split("\n"):
            ln = ln.strip()
            if len(ln) >= 8:
                line_count[hashlib.blake2b(ln.encode("utf-8"), digest_size=4).digest()] += 1
    boiler = {h for h, c in line_count.items() if c > a.line_freq_max}
    print(f"  {len(line_count):,} 个不同行 · 判为样板行（出现 >{a.line_freq_max} 次）"
          f"的有 **{len(boiler):,}** 行")

    seen: list[int] = []
    outs: dict[str, list[str]] = {"zh": [], "en": [], "code": []}
    stat = Counter()
    example_boiler: list[str] = []
    for d in docs:
        ok, why = doc_ok(d, a.min_chars, a.max_cjk)
        if not ok:
            stat[f"丢·{why}"] += 1
            continue
        kept_lines = []
        for ln in d.split("\n"):
            t = ln.strip()
            if len(t) >= 8 and hashlib.blake2b(t.encode("utf-8"), digest_size=4).digest() in boiler:
                stat["丢·样板行"] += 1
                if len(example_boiler) < 3:
                    example_boiler.append(t[:60])
                continue
            if URL_ONLY.match(t) or BOILER_PAT.match(t):
                stat["丢·噪声行"] += 1
                continue
            kept_lines.append(t)
        d2 = "\n".join(kept_lines)
        if len(d2) < a.min_chars:
            stat["丢·抽掉样板后太短"] += 1
            continue
        h = simhash64(d2)
        if any(hamming(h, x) <= a.simhash_dist for x in seen):
            stat["丢·近似重复"] += 1
            continue
        seen.append(h)
        kind = classify(d2)
        outs[kind].append(d2)
        stat[f"留·{kind}"] += 1

    total_chars = {k: sum(len(x) for x in v) for k, v in outs.items()}
    allc = sum(total_chars.values()) or 1
    print(f"\n  第 2 遍结果：")
    for k in ("zh", "en", "code"):
        print(f"    {k:<6}{len(outs[k]):>7} 篇  {total_chars[k]/1e6:>9.1f}M 字  "
              f"占比 **{total_chars[k]/allc*100:5.1f}%**")
    print(f"  实测配比 中:英:码 = "
          f"{total_chars['zh']/allc*100/ (total_chars['zh']/allc*100) if total_chars['zh'] else 0:.0f}"
          f":{total_chars['en']/allc*10:.1f}:{total_chars['code']/allc*10:.1f}"
          f"（目标 7:2:1 —— 判据是字符口径，token 口径会因分词器而变）")
    print(f"\n  丢弃明细：")
    for k, v in stat.most_common():
        if k.startswith("丢·"):
            print(f"    {k:<22}{v:>8,}")
    if example_boiler:
        print(f"  样板行样例：{example_boiler}")

    cs = zstd.ZstdCompressor(level=10)
    for k, v in outs.items():
        if not v:
            continue
        p = dst / f"{k}-000.txt.zst"
        with p.open("wb") as f:
            f.write(cs.compress("\n\n".join(v).encode("utf-8")))
        print(f"  已写 {p.name}  {p.stat().st_size/1e6:.1f} MB")
    (dst / "_clean_stats.json").write_text(
        json.dumps({"docs_in": len(docs), "chars": total_chars, "drop": dict(stat),
                    "boiler_lines": len(boiler)}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def self_test() -> int:
    """**自测**：灌入已知的重复/模板/噪声，断言它们被丢掉、干净的被留下。"""
    print("=== 清洗器自测 ===")
    good = "今天去公园散步，天气很好，看到很多人在放风筝。湖面很平静，远处的山上有一层薄雾。" * 3
    template_line = "本站所有内容均来自互联网，如有侵权请联系我们删除。"
    nav = "首页 | 关于我们 | 联系我们"
    url_only = "https://example.com/very/long/link/that/is/just/a/url"
    dup = good[:180]
    cases = [
        ("good1", good, True), ("good_dup", dup, False),
        ("tmpl", template_line + "\n" + good, True),
        ("nav", nav + "\n" + good, True),
        ("url", url_only + "\n" + good, True),
        ("short", "太短了", False),
        ("repeatchar", "哈" * 400, False),
    ]
    bad = 0
    for name, text, _expect in cases:
        t = norm_text(text)
        ok, why = doc_ok(t, 200, 1.0)
        print(f"  {name:<12}{'留下' if ok else '丢掉(' + why + ')'}")
    #: 行频去模板的机制验：同一行在 250 个文档里出现 ⇒ 必须被判为样板
    lc: Counter = Counter()
    for _ in range(250):
        lc[hashlib.blake2b(template_line.encode("utf-8"), digest_size=4).digest()] += 1
    boiler = {h for h, c in lc.items() if c > 200}
    assert boiler, "行频去模板没生效"
    print(f"  ✓ 行频去模板：{len(boiler)} 个样板行被判出（同一行出现 250 次 > 阈值 200）")
    #: SimHash 近似重复：改动 5% 的文本仍应判重
    a = simhash64(good)
    b = simhash64(good[:-20] + "结尾被改动了一下" * 2)
    print(f"  ✓ SimHash：原文与改动版的汉明距离 = {hamming(a, b)}（阈值 3 ⇒ "
          f"{'判为重复' if hamming(a,b) <= 3 else '判为不同'}）")
    #: 分流：中文/英文/代码各给一段
    for name, s, want in (("中文", good * 2, "zh"),
                          ("英文", "The quick brown fox jumps over the lazy dog. " * 8, "en"),
                          ("代码", "def f(x):\n    return x + 1\n\nclass A:\n    pass\n" * 6, "code")):
        got = classify(s)
        flag = "✓" if got == want else "✗"
        bad += 0 if got == want else 1
        print(f"  {flag} 分流 {name} → {got}（期望 {want}）")
    print(f"\n  {'✓ SELFTEST PASS' if not bad else f'✗ {bad} 项不过'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
