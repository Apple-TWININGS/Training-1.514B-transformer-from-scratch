"""量化 SFT 语料的重复污染程度（用户说约 26% 复读率来自语料污染）。

检查对象：这个虚构世界的全部 SFT 原料
    · 小模型语料/*.docx + *.txt   （21 篇故事/设定）
    · 陈深的世界/（游戏：play_story.js、桌宠对话存档、index.html…）
    · pet.py（桌宠源码，含人设字符串）

四个指标
--------
① 段落级精确重复：按空行/换行切段，完全相同段落的字符占比
② 8-gram 唯一率（1 - 该值 = 复读率）—— 与生成端同一口径，可直接对照
③ 句子级重复：按「。！？\n」切句，完全相同句子的字符占比
④ 近似重复段（MinHash 粗筛，Jaccard ≥ 0.9）—— 换皮重复
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import zipfile
from collections import Counter

DIRS = [
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料"),
    pathlib.Path(r"D:\my_projects\陈深的世界"),
    pathlib.Path(r"C:\Users\wangx37\.dsh\attachments\v1\files\1d"),
]
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\sft_corpus_dup.json")


def text_of(p: pathlib.Path) -> str:
    try:
        if p.suffix.lower() == ".docx":
            with zipfile.ZipFile(p) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            return re.sub(r"<[^>]+>", "", xml)
        if p.stat().st_size > 4_000_000:
            return ""
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:  # noqa: BLE001
        return ""


def main():
    parts, files = [], 0
    for base in DIRS:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".docx", ".txt", ".md", ".py", ".js",
                                                    ".json", ".html", ".bak", ".jinja"):
                t = text_of(p)
                if t:
                    parts.append(t)
                    files += 1
    blob = "\n".join(parts)
    n = len(blob)
    print(f"读入 {files} 个文件 · {n:,} 字")

    # ① 段落级精确重复
    paras = [x.strip() for x in re.split(r"\n\s*\n|\r\n\s*\r\n", blob) if x.strip()]
    cnt = Counter(hashlib.blake2b(p.encode(), digest_size=8).digest() for p in paras)
    dup_chars = sum(len(p) for p in paras
                    if cnt[hashlib.blake2b(p.encode(), digest_size=8).digest()] > 1)
    print(f"① 段落 {len(paras):,} 段 · 出现在多个副本里的字符 {dup_chars:,} = "
          f"{dup_chars/max(n,1)*100:.1f}%")

    # ② 8-gram 唯一率
    t = re.sub(r"\s+", "", blob)
    g8 = [t[i:i + 8] for i in range(max(0, len(t) - 8))]
    uniq8 = len(set(g8)) / max(1, len(g8))
    print(f"② 8-gram {len(g8):,} 个 · 唯一率 {uniq8:.4f} → **复读率 {(1-uniq8)*100:.1f}%**")

    # ③ 句子级
    sents = [s.strip() for s in re.split(r"[。！？\n]", blob) if len(s.strip()) >= 6]
    sc = Counter(hashlib.blake2b(s.encode(), digest_size=8).digest() for s in sents)
    sdup = sum(len(s) for s in sents
               if sc[hashlib.blake2b(s.encode(), digest_size=8).digest()] > 1)
    schars = sum(len(s) for s in sents)
    print(f"③ 句 {len(sents):,} 句 · 重复句字符占比 {sdup/max(schars,1)*100:.1f}%")

    # ④ 近似重复段（粗 MinHash：16 个最小哈希比）
    def shingles(x: str):
        x = re.sub(r"\s+", "", x)
        return {x[i:i + 5] for i in range(max(0, len(x) - 5))}

    def sketch(x: str, k: int = 16):
        return sorted((hash(s) & 0xFFFFFFFF for s in shingles(x)))[:k]

    big = [p for p in paras if len(p) >= 80]
    sk = [(p, sketch(p)) for p in big]
    near = 0
    seen = []
    for p, s in sk:
        hit = False
        for _q, s2 in seen[-4000:]:
            inter = len(set(s) & set(s2))
            if inter / max(1, len(set(s) | set(s2))) >= 0.9:
                hit = True
                break
        if hit:
            near += 1
        else:
            seen.append((p, s))
    print(f"④ 长段 {len(big):,} 段 · 近似重复（Jaccard≥0.9）{near:,} 段 = "
          f"{near/max(len(big),1)*100:.1f}%")

    rep = {"files": files, "chars": n, "paras": len(paras),
           "para_dup_pct": round(dup_chars / max(n, 1) * 100, 2),
           "uniq8": round(uniq8, 4), "rep_rate_pct": round((1 - uniq8) * 100, 2),
           "sent_dup_pct": round(sdup / max(schars, 1) * 100, 2),
           "near_dup_pct": round(near / max(len(big), 1) * 100, 2)}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
