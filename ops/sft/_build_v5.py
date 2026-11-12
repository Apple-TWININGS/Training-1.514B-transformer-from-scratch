# -*- coding: utf-8 -*-
"""SFT v5：按用户口径重排两版（2026-11-12）

口径（最终版）：
  · 医疗合计砍到 **10,000**
  · `law_qa`：专业 90,000 / 通用 15,000
  · **专业版独有**：象屿培训、印尼法规、公司制度（通用版一律剔除，含印尼语内容）
  · **两版都有**：GB标准、招投标、工程建设、审计合规、金融财务、CPA
  · 小说：专业版只留 **10,000**（降低"流畅编造"），通用版 60,000
  · 百科 120,000；专业版推理/代码留 60%，通用版全保留
  · 并入 api_gen/*.jsonl；超出 75 万从通用大桶按比例削（行为型不动）

输入：sft_pro_v3.json / sft_general_v3.json + api_gen/*.jsonl
输出：sft_pro_v5.json / sft_general_v5.json + manifest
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
import re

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
#: 专业版独有（通用版剔除）
PRO_ONLY = ("xiangyu", "id_regs", "company_policy")
#: 满了以后还能继续削的通用大桶
TRIM_ORDER = ("baike_qa", "knowledge", "wikidata_qa", "k12_text", "cot_math",
              "novel_persona", "baike_", "kb_baike")
ID_WORDS = re.compile(r"\b(yang|dan|untuk|dengan|tidak|adalah|pada|dari|dalam|akan|telah)\b", re.I)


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


def keep_cap(rows, pred, cap, rnd):
    hit = [r for r in rows if pred(r)]
    if len(hit) <= cap:
        return rows, len(hit), 0
    rnd.shuffle(hit)
    drop = set(id(r) for r in hit[cap:])
    return [r for r in rows if id(r) not in drop], cap, len(drop)


def is_indonesian(r):
    tg = str(r.get("tag", ""))
    if tg.startswith(("id_regs", "xiangyu")):
        return True
    return len(ID_WORDS.findall(str(r.get("answer", ""))[:400])) >= 4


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
        print(f"\n{name}: 起点 {len(rows):,}")

        #: ① 医疗 → 10k
        rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")).startswith(MED_TAGS),
                                   10_000, rnd)
        print(f"  ① 医疗 {kept:,} / 砍 {cut:,}")

        #: ② 法律：专业 90k / 通用 15k
        law_cap = 90_000 if key == "pro" else 15_000
        rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")).startswith("law_qa"),
                                   law_cap, rnd)
        print(f"  ② law_qa {kept:,} / 砍 {cut:,}")

        #: ③ 百科 / 小说（专业版小说只留 1 万，降低幻觉倾向）
        rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")) == "baike_qa", 120_000, rnd)
        print(f"  ③ baike_qa {kept:,} / 砍 {cut:,}")
        novel_cap = 10_000 if key == "pro" else 60_000
        rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")) == "novel_persona",
                                   novel_cap, rnd)
        print(f"  ④ novel_persona {kept:,} / 砍 {cut:,}（cap {novel_cap:,}）")

        #: ④b 合同：专业版全留，通用版只留 1.5 万（合同属于专业能力）
        if key == "gen":
            rows, kept, cut = keep_cap(rows, lambda r: str(r.get("tag", "")) == "contract",
                                       15_000, rnd)
            print(f"  ④b contract {kept:,} / 砍 {cut:,}")

        #: ⑤ 专业版：推理/代码各留 60%
        if key == "pro":
            for tags, label in ((COT_TAGS, "cot"), (CODE_TAGS, "code")):
                hit = [r for r in rows if str(r.get("tag", "")).startswith(tags)]
                keep_n = int(len(hit) * 0.6)
                rnd.shuffle(hit)
                drop = set(id(r) for r in hit[keep_n:])
                rows = [r for r in rows if id(r) not in drop]
                print(f"  ⑤ {label}* {keep_n:,} / 砍 {len(drop):,}")

        #: ⑥ 通用版剔除专业独有 + 印尼语
        if key == "gen":
            before = len(rows)
            rows = [r for r in rows
                    if not str(r.get("tag", "")).startswith(PRO_ONLY) and not is_indonesian(r)]
            print(f"  ⑥ 剔除专业独有/印尼语 {before - len(rows):,} 条")

        #: ⑦ 并入 API（通用版同样剔除专业独有）
        seen = {key_of(r) for r in rows}
        add = []
        for r in api_rows:
            if key == "gen" and str(r.get("tag", "")).startswith(PRO_ONLY):
                continue
            k = key_of(r)
            if k in seen:
                continue
            seen.add(k)
            add.append(r)
        rows += add
        print(f"  ⑦ +API {len(add):,} → {len(rows):,}")

        #: ⑧ 超目标就从通用大桶削
        if len(rows) > a.target:
            excess = len(rows) - a.target
            for tag in TRIM_ORDER:
                if excess <= 0:
                    break
                hit = [r for r in rows if str(r.get("tag", "")).startswith(tag)]
                cut_n = min(excess, max(0, len(hit) - 30_000))
                if cut_n <= 0:
                    continue
                rnd.shuffle(hit)
                drop = set(id(r) for r in hit[:cut_n])
                rows = [r for r in rows if id(r) not in drop]
                excess -= cut_n
                print(f"  ⑧ 削 {tag:<14} -{cut_n:,}")

        tags = collections.Counter(r.get("tag", "?") for r in rows)
        print(f"  最终 {len(rows):,} · top {tags.most_common(8)}")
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
