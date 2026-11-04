"""双语法规 → 独立 SFT 桶（**带 citation + pasal + 可溯源的 PDF 页码**）。

为什么必须单独一个桶，不能混进通用桶
------------------------------------
法规问答的全部价值在「可溯源」：回答里引的条款必须能回到
`Permen LH/BPLH No. 5/2026 第 12 条 · PDF 第 47 页`。
一旦混进 `sft_law_qa` 那种通用桶，答案被截断/改写后出处就丢了，
模型会开始"编法条"——这比答不上来危险得多。

输入
----
`D:\\_work\\id_regs\\id_regs_v5_plus_zh.jsonl`（6,040 条，含 text_id 印尼原文 + text_zh 中文解读）

输出
----
`docs/sft/buckets_final6/sft_id_regs.jsonl`

每条：
  prompt  = 中文提问（带法规号 + 条号，让模型学会"先定位再解释"）
  answer  = 【原文】印尼语 + 【中文要点】中文解读
  另有 citation / pasal / year / bab / source_pdf / page 六个溯源字段

    py _build_id_regs_sft.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

SRC = pathlib.Path(r"D:\_work\id_regs\id_regs_v5_plus_zh.jsonl")
OUT = pathlib.Path(r"docs\sft\buckets_final6\sft_id_regs.jsonl")
MIN_ZH, MAX_ZH = 60, 3000

#: 把 citation 整理成中文能读的样子
KIND_ZH = {
    "UU": "法律（Undang-Undang）",
    "PP": "政府条例（Peraturan Pemerintah）",
    "Perpres": "总统条例（Peraturan Presiden）",
    "Permen": "部长条例（Peraturan Menteri）",
    "Kepmen": "部长决定（Keputusan Menteri）",
    "PMK": "财政部长条例（PMK）",
    "PSAK": "财务会计准则（PSAK）",
    "SAK EP": "私营实体会计准则（SAK EP）",
    "法规": "法规",
}


def kind_of(cite: str) -> str:
    for k in ("SAK EP", "PSAK", "PMK", "Perpres", "Permen", "Kepmen", "UU", "PP", "法规"):
        if cite.startswith(k):
            return KIND_ZH.get(k, k)
    return "法规"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_ok = n_skip = 0
    seen: set[str] = set()
    kinds: dict[str, int] = {}
    years: dict[str, int] = {}

    with open(out, "w", encoding="utf-8") as fh:
        for line in open(src, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            cite = (r.get("citation") or "").strip()
            pasal = str(r.get("pasal") or "").strip()
            year = str(r.get("year") or "").strip()
            zh = (r.get("text_zh") or "").strip()
            idn = (r.get("text_id") or "").strip()
            if not cite or not zh:
                n_skip += 1
                continue
            if not (MIN_ZH <= len(zh) <= MAX_ZH):
                n_skip += 1
                continue
            #: 去重：同一法规同一条号只留一条（补丁号 §N 保留）
            key = cite + "\x00" + pasal
            if key in seen:
                n_skip += 1
                continue
            seen.add(key)

            #: ⚠️ citation 必须带年号：`UU No. 7` 会指向**历年多个**同名法规，
            #: 只有 `UU No. 7/1989` 才唯一。原始文件名是 `UU No. 7_1989.pdf`，
            #: 提取时把 `_1989` 剥掉了，这里补回来。
            if year and year.isdigit() and "/" not in cite and not cite.endswith(year):
                cite = f"{cite}/{year}"

            where = f"{cite} 第 {pasal} 条" if pasal and not pasal.startswith("§") \
                else f"{cite}（{pasal or '正文'}）"
            prompt = (f"印尼{kind_of(cite)}《{cite}》{('第 ' + pasal + ' 条') if (pasal and not pasal.startswith('§')) else (pasal or '正文')}"
                      f"是怎么规定的？请给出原文并说明对冶炼企业的要求。")
            answer = (f"【原文（印尼语）】\n{idn[:2200]}\n\n"
                      f"【中文要点】\n{zh[:2200]}")

            rec = {
                "prompt": prompt,
                "answer": answer,
                "source": "id_regs_bilingual",
                "tag": "id_regs",
                "reason": "印尼法规条级双语对照（原文+中文解读，可溯源）",
                #: ↓ 六个溯源字段：缺一个就没法回查 PDF
                "citation": cite,
                "pasal": pasal,
                "year": year,
                "bab": (r.get("bab") or "")[:60],
                "source_pdf": r.get("source_pdf") or "",
                "page": r.get("page") or 0,
                "lang_src": "id",
                "lang_tgt": "zh",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
            kinds[cite.split()[0] if cite.split() else "?"] = \
                kinds.get(cite.split()[0] if cite.split() else "?", 0) + 1
            years[year] = years.get(year, 0) + 1

    lens = []
    for line in open(out, encoding="utf-8"):
        lens.append(len(json.loads(line)["answer"]))
    lens.sort()
    q = lambda x: lens[min(len(lens) - 1, int(x * len(lens)))] if lens else 0
    print(f"写入 {n_ok:,} 条 · 跳过 {n_skip:,}")
    print(f"  答案长度 p10 {q(.1)} / p50 {q(.5)} / p90 {q(.9)} 字")
    print(f"  按法规类型: {dict(sorted(kinds.items(), key=lambda kv: -kv[1]))}")
    print(f"  按年份: {dict(sorted(years.items(), key=lambda kv: kv[0]))}")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")

    #: 抽一条看格式
    first = json.loads(open(out, encoding="utf-8").readline())
    print("\n=== 抽样 ===")
    print("prompt:", first["prompt"][:100])
    print("answer:", first["answer"][:200].replace("\n", " | "))
    print("溯源:", {k: first[k] for k in ("citation", "pasal", "year", "source_pdf", "page")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
