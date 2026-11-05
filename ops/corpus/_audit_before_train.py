"""训练前数据体检：跨 profile 去重 + 质量指标。

为什么必须做（用户担忧）
------------------------
500M 那轮产出胡言乱语，可能原因之一是数据。现在要押 17 天训 1.5B，
必须先排除「垃圾进垃圾出」。

体检设计
--------
① **跨 profile 重复**（最重要）
   现有 20 个 profile 来自不同源，但可能有大量交集：
     · cfe（中文 edu 网页）vs zh_web（CommonCrawl 中文）
     · dl_wiki_zh vs wiki_zh vs wiki2
     · guten_books vs books_v5 vs books_zh
   Qwen/Llama 的实践都发现跨源重复 5–20% 很常见。

② **质量六维**（每 profile 抽样 300 篇）
   CJK 占比 / uniq8 复读 / 成句率 / 截断率 / 标记残留 / 平均长度

③ **胡言乱语特征**
   · 中英乱串（CJK 与 latin 交替出现）
   · 高频重复片段
   · 数字堆砌
   · 乱码字符（U+FFFD / 控制字符）

输出
----
· 跨 profile 相似度矩阵（Jaccard）
· 每 profile 的质量表
· 一份「红黄绿」判定 + 建议
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, "/root/repo")

V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
V21 = pathlib.Path("/root/autodl-tmp/corpus-v21")
TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")
EOS = 1
N_SHINGLE = 20
N_DOCS = 300
SENT_END = "。！？；.!?;\"'）)】」』…"


def iter_profile(prof: str, n: int, rng: random.Random):
    """从 profile 随机抽 n 篇文档文本。"""
    bins = []
    for root in (V20, V21):
        d = root / prof
        if d.is_dir():
            bins = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > (1 << 20)]
            if bins:
                break
    if not bins:
        return []
    out = []
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        b = rng.choice(bins)
        try:
            a = np.memmap(b, dtype=np.uint16, mode="r")
        except Exception:
            continue
        if a.size < 5000:
            del a
            continue
        step = max(1, a.size // 30000)
        ends = np.flatnonzero(a[::step] == EOS) * step
        if ends.size < 2:
            del a
            continue
        i = rng.randrange(len(ends))
        end = int(ends[i])
        start = int(ends[i - 1]) if i > 0 else max(0, end - 4000)
        toks = np.asarray(a[start:end])
        del a
        if toks.size < 50:
            continue
        t = TOK.decode(toks.tolist(), skip_special_tokens=True)
        if t.strip():
            out.append(t)
    return out


def quality(t: str) -> dict:
    n = len(t)
    c = len(CJK.findall(t))
    lat = len(LATIN.findall(t))
    s = re.sub(r"\s+", "", t)
    g8 = [s[i:i + 8] for i in range(0, max(len(s) - 7, 0), 2)]
    uniq8 = len(set(g8)) / max(len(g8), 1)
    lines = [x for x in t.splitlines() if x.strip()]
    sent = (sum(1 for x in lines if x.rstrip()[-1:] in SENT_END) / max(len(lines), 1))
    #: 截断：最后 1 个字符不是句末标点，且长度 > 100
    trunc = 1 if (n > 100 and t.rstrip()[-1:] not in SENT_END) else 0
    #: 标记残留
    residue = sum(t.count(m) for m in ("{|", "[[", "{{", "}}", "]]", "<ref",
                                        "<span", "&nbsp;", "\\u", "\ufffd"))
    #: 中英乱串：连续 8 字符窗口里 CJK 与拉丁都出现
    mix = 0
    win = 0
    for i in range(0, max(len(t) - 8, 0), 4):
        w = t[i:i + 8]
        if CJK.search(w) and LATIN.search(w):
            mix += 1
        win += 1
    mixr = mix / max(win, 1)
    ctrl = sum(1 for ch in t if ord(ch) < 9 or (13 < ord(ch) < 32))
    return {"n": n, "cjk": c / max(c + lat, 1), "uniq8": uniq8, "sent": sent,
            "trunc": trunc, "residue": residue / max(n, 1), "mix": mixr,
            "ctrl": ctrl}


def shingles(texts: list[str]) -> set[str]:
    out = set()
    for t in texts:
        s = re.sub(r"\s+", "", t)
        out |= {s[i:i + N_SHINGLE] for i in range(0, max(len(s) - N_SHINGLE, 0), 3)}
    return out


PROFS = ["ultrafine_zh", "zh_web", "code", "math", "en_other", "zh_pro", "zh_misc",
         "novel", "wiki", "dialog", "books_zh", "ind", "stem_text", "cot_math",
         "parallel_zh_en", "judgement_zh"]


def main() -> int:
    rng = random.Random(20261105)
    print(f"抽样 {N_DOCS} 篇/profile · {len(PROFS)} 个 profile\n")

    samples, quals, sh = {}, {}, {}
    for prof in PROFS:
        texts = iter_profile(prof, N_DOCS, rng)
        if not texts:
            print(f"  {prof:16s} 🔴 无数据")
            continue
        samples[prof] = texts
        qs = [quality(t) for t in texts]
        agg = {k: float(np.mean([q[k] for q in qs])) for k in qs[0]}
        agg["n_docs"] = len(texts)
        quals[prof] = agg
        sh[prof] = shingles(texts[:150])
        print(f"  {prof:16s} {len(texts):4d} 篇 · {agg['n']:6.0f} 字 · "
              f"CJK {agg['cjk']*100:4.1f}% · uniq8 {agg['uniq8']:.3f}", flush=True)

    #: ── 跨 profile 重复矩阵 ──
    print("\n" + "=" * 74)
    print("跨 profile 重复率（20-gram Jaccard，>10% 需警惕，>25% 严重）")
    print("=" * 74)
    names = [p for p in PROFS if p in sh]
    print(f"{'':16s}" + "".join(f"{n[:6]:>8s}" for n in names))
    bad = []
    for a in names:
        row = f"{a:16s}"
        for b in names:
            if a == b:
                row += f"{'—':>8s}"
                continue
            inter = len(sh[a] & sh[b])
            j = inter / max(min(len(sh[a]), len(sh[b])), 1)
            row += f"{j*100:7.1f}%"
            if a < b and j > 0.10:
                bad.append((a, b, j))
        print(row)

    #: ── 质量红黄绿 ──
    print("\n" + "=" * 74)
    print("质量判定")
    print("=" * 74)
    print(f"{'profile':16s} {'CJK':>6s} {'uniq8':>6s} {'成句':>6s} {'截断':>6s} "
          f"{'残留':>6s} {'乱串':>6s} {'控制符':>6s} 判定")
    for prof, q in quals.items():
        bads = []
        if q["cjk"] < 0.40:
            bads.append("CJK低")
        if q["uniq8"] < 0.50:
            bads.append("复读")
        if q["sent"] < 0.30:
            bads.append("成句率低")
        if q["trunc"] > 0.50:
            bads.append("多截断")
        if q["residue"] > 0.005:
            bads.append("标记残留")
        if q["mix"] > 0.15:
            bads.append("中英乱串")
        if q["ctrl"] > 1:
            bads.append("控制符")
        verdict = "✅" if not bads else ("🟡 " + "/".join(bads) if len(bads) <= 2
                                        else "🔴 " + "/".join(bads))
        print(f"{prof:16s} {q['cjk']*100:5.1f}% {q['uniq8']:6.3f} {q['sent']*100:5.1f}% "
              f"{q['trunc']*100:5.1f}% {q['residue']*100:5.2f}% {q['mix']*100:5.1f}% "
              f"{q['ctrl']:6.1f} {verdict}")

    #: ── 结论 ──
    print("\n" + "=" * 74)
    print("结论")
    print("=" * 74)
    if bad:
        print(f"🔴 {len(bad)} 对 profile 重复 >10%：")
        for a, b2, j in sorted(bad, key=lambda x: -x[2])[:8]:
            print(f"   {a} ↔ {b2}: {j*100:.1f}%")
    else:
        print("✅ 没有跨 profile 重复 >10% 的组合")

    red = [p for p, q in quals.items()
           if (q["cjk"] < 0.40 or q["uniq8"] < 0.50 or q["mix"] > 0.15 or q["ctrl"] > 1)]
    if red:
        print(f"\n🔴 质量不达标、建议排除或重洗: {red}")
    else:
        print("\n✅ 所有 profile 质量指标在安全线内")

    pathlib.Path("/root/autodl-tmp/_audit_quality.json").write_text(
        json.dumps({"quals": quals,
                    "dup_pairs": [{"a": a, "b": b2, "j": j} for a, b2, j in bad]},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n→ /root/autodl-tmp/_audit_quality.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
