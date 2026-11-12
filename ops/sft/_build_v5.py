# -*- coding: utf-8 -*-
"""SFT v5：按用户口径重排两版，目标 **每版约 75 万条**（2026-11-12）

口径：
  · 医疗合计砍到 **10,000**
  · `law_qa`：专业 70,000 / 通用 15,000
  · 推理与代码：专业版保留 60%（让配额给业务），**通用版全保留**
  · 百科 197,914 → 120,000；小说 87,642 → 60,000
  · 并入 api_gen/*.jsonl（清华/象屿/CPA/招投标/GB/印尼/内控/财税/数理计/大模型…）
  · 若仍超出 75 万，从「通用型大桶」按比例继续削（baike_qa/knowledge/wikidata_qa/k12_text/cot_math）
      —— 行为型（tool/format/refusal/eq/safety）一条不削

输入：sft_pro_v3.json / sft_general_v3.json + /root/autodl-tmp/sft/api_gen/*.jsonl
输出：sft_pro_v5.json / sft_general_v5.json（+ manifest）
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import io
import json
import os
import random

V3 = {"pro": "/root/autodl-tmp/sft/sft_pro_v3.json",
      "gen": "/root/autodl-tmp/sft/sft_general_v3.json"}
OUT = {"pro": "/root/autodl-tmp/sft/sft_pro_v5.json",
       "gen": "/root/autodl-tmp/sft/sft_general_v5.json"}
API_DIR = "/root/autodl-tmp/sft/api_gen"
MAN = "/root/autodl-tmp/sft/sft_v5_manifest.json"
TARGET = 750_000

MED_TAGS = ("medical", "medical_qa", "kb_med")
COT_TAGS = ("cot_math", "cot_zh", "logic_cot_zh", "cot_zh_business")
CODE_TAGS = ("code", "code_impl", "code_test", "debug")
#: 满了以后还能继续削的「通用大桶」（行为型绝不削）
TRIM_ORDER = ("baike_qa", "knowledge", "wikidata_qa", "k12_text", "cot_math",
              "novel_persona", "baike_", "kb_baike")


def key_of(r):
    return hashlib.sha1(("".join(str(r.get("prompt", "")).split()) + "\x00" +
                         "".join(str(r.get("answer", "")).split())[:400]).encode()).hexdigest()


def load(p):
    d = json.load(io.open(p, encoding="utf-8"))
    return d["sft"] if isinstance(d, dict) and "sft" in d else d


def load_api():
    rows, per = [], {}
    for p in sorted(glob.glob(os.path.join(API_DIR, "*.jsonl"))):
        n0 = len(rows)
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("prompt") and r.get("answer"):
                rows.append({"prompt": r["prompt"], "answer": r["answer"],
                             "tag": r.get("tag") or os.path.basename(p)[:-6]})
        per[os.path.basename(p)[:-6]] = len(rows) - n0
    return rows, per


def keep_cap(rows, tag_pred, cap, rnd):
    """把 tag_pred 命中的记录随机裁到 cap 条（线性时间）。"""
    hit = [r for r in rows if tag_pred(r)]
    if len(hit) <= cap:
        return rows, len(hit), 0
    rnd.shuffle(hit)
    drop = set(id(r) for r in hit[cap:])
    return [r for r in rows if id(r) not in drop], cap, len(drop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--target", type=int, default=TARGET)
    ap.add_argument("--seed", type=int, default=20261112)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    api_rows, per_api = load_api()
    print(f"API 新生成 {len(api_rows):,}：{dict(sorted(per_api.items(), key=lambda kv: -kv[1]))}")

    man = {}
    for key, name in (("pro", "专业版"), ("gen", "通用版")):
        rows = load(V3[key])
        n0 = len(rows)
        print(f"\n{name}: 起点 {n0:,}")
        #: ① 医疗 → 10k
        rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")).startswith(MED_TAGS),
                                   10_000, rnd)
        print(f"  ① 医疗 {kept:,} / 砍 {cut:,}")
        #: ② 法律
        law_cap = 70_000 if key == "pro" else 15_000
        rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")).startswith("law_qa"),
                                   law_cap, rnd)
        print(f"  ② law_qa {kept:,} / 砍 {cut:,}")
        #: ②b 合同：通用版只留 20k（专业版保留全部，业务价值在那）\n        if key == "gen":\n            rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")) == "contract",\n                                       20_000, rnd)\n            print(f"  ②b contract {kept:,} / 砍 {cut:,}")\n        #: ③ 百科 / 小说
        rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")) == "baike_qa", 120_000, rnd)
        print(f"  ③ baike_qa {kept:,} / 砍 {cut:,}")
        rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")) == "novel_persona", 60_000, rnd)
        print(f"  ④ novel_persona {kept:,} / 砍 {cut:,}")
        #: ⑤ 专业版：推理/代码留 60%
        if key == "pro":
            for tags, label in ((COT_TAGS, "cot"), (CODE_TAGS, "code")):
                hit = [r for r in rows if str(r.get("tag", "")).startswith(tags)]
                keep_n = int(len(hit) * 0.6)
                rnd.shuffle(hit)
                drop = set(id(r) for r in hit[keep_n:])
                rows = [r for r in rows if id(r) not in drop]
                print(f"  ⑤ {label}* {keep_n:,} / 砍 {len(drop):,}")
        #: ⑥ 并入 API 数据
        seen = {key_of(r) for r in rows}
        add = []
        for r in api_rows:
            k = key_of(r)
            if k in seen:
                continue
            seen.add(k)
            add.append(r)
        rows += add
        print(f"  ⑥ +API {len(add):,} → {len(rows):,}")
        #: ⑦ 还超目标就从「通用大桶」按比例削，行为型不动
        if len(rows) > a.target:
            excess = len(rows) - a.target
            for tag in TRIM_ORDER:
                if excess <= 0:
                    break
                hit = [r for r in rows if str(r.get("tag", "")).startswith(tag)]
                if not hit:
                    continue
                cut_n = min(excess, max(0, len(hit) - 30_000))
                if cut_n <= 0:
                    continue
                rnd.shuffle(hit)
                drop = set(id(r) for r in hit[:cut_n])
                rows = [r for r in rows if id(r) not in drop]
                excess -= cut_n
                print(f"  ⑦ 削 {tag:<14} -{cut_n:,}")
        tags = collections.Counter(r.get("tag", "?") for r in rows)
        print(f"  最终 {len(rows):,} 条 · top {tags.most_common(8)}")
        man[name] = {"n": len(rows), "tags": dict(tags)}
        if a.apply:
            json.dump({"sft": rows}, io.open(OUT[key], "w", encoding="utf-8"), ensure_ascii=False)
            print(f"  已写 → {OUT[key]}")
    if a.apply:
        json.dump({"api_generated": per_api, "versions": man},
                  io.open(MAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    else:
        print("\n（dry-run）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
