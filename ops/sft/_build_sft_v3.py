# -*- coding: utf-8 -*-
"""构建 SFT v3：去重 / 折镜像 / 限额 / 脱敏 / 合并新增数据（2026-11-12）

依据生产版审计（docs/sft/SFT审计-生产版-20261112.md）。所有步骤都**只写新文件**，
原始文件不动。

步骤：
  ① 跨文件逐字去重（工业 + 代码两文件 union）
  ② 镜像折叠：同一 (prompt, answer) 超过 keep 份 → 只留 keep 份
     （code_impl 在工业版里是 4 份、代码版 3 份）
  ③ 限额：law_qa ≤ 50,000（已由 _trim_law_qa 裁过）· cot_math ≤ 60,000 · medical ≤ 20,000
  ④ 脱敏：id_regs 的邮箱/手机号/人名打码
  ⑤ 合并新增：format_5k.json + honest_6k.json

用法：
  python ops/sft/_build_sft_v3.py --dry-run          # 只报数字
  python ops/sft/_build_sft_v3.py --apply            # 真写文件
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re

IND = "/root/autodl-tmp/sft/pair_industrial_v2_law50k.json"
COD = "/root/autodl-tmp/sft/pair_code_fmt.json"
ADDON = ["/root/autodl-tmp/sft/format_5k.json", "/root/autodl-tmp/sft/honest_6k.json"]
OUT_IND = "/root/autodl-tmp/sft/pair_industrial_v3.json"
OUT_COD = "/root/autodl-tmp/sft/pair_code_v3_unique.json"
OUT_MANIFEST = "/root/autodl-tmp/sft/sft_v3_manifest.json"

CAPS = {"law_qa": 50_000, "cot_math": 60_000, "medical": 20_000}
MIRROR_KEEP = 1                      #: 同一问答最多保留几份

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\d)(?:\+62|0)8\d{7,11}(?!\d)")
PERSON_EN = re.compile(r"\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")


def key_of(r):
    s = (str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode("utf-8")
    return hashlib.sha1(s).hexdigest()


def desensitize(r):
    a = str(r.get("answer", ""))
    a2 = EMAIL.sub("[邮箱]", a)
    a2 = PHONE.sub("[电话]", a2)
    a2 = PERSON_EN.sub(lambda m: m.group(1)[0] + "*** " + m.group(2)[0] + "***", a2)
    r = dict(r)
    r["answer"] = a2
    if "prompt" in r:
        p = str(r["prompt"])
        r["prompt"] = PERSON_EN.sub(lambda m: m.group(1)[0] + "*** " + m.group(2)[0] + "***",
                                    PHONE.sub("[电话]", EMAIL.sub("[邮箱]", p)))
    return r


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    return d["sft"] if isinstance(d, dict) and "sft" in d else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--seed", type=int, default=20261112)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    ind = load(IND)
    cod = load(COD)
    addons = []
    for p in ADDON:
        if os.path.isfile(p):
            addons.extend(load(p))
    print(f"输入：industrial {len(ind):,} · code {len(cod):,} · 新增 {len(addons):,}")

    #: ① 跨文件去重（code 优先判重：先收 ind，再收 code 独有）
    seen = set()
    ind_out, dropped_ind_dup = [], 0
    for r in ind:
        k = key_of(r)
        if k in seen:
            dropped_ind_dup += 1
            continue
        seen.add(k)
        ind_out.append(r)
    code_only, dropped_code_dup = [], 0
    for r in cod:
        k = key_of(r)
        if k in seen:
            dropped_code_dup += 1
            continue
        seen.add(k)
        code_only.append(r)
    print(f"  ① 去重：ind 内重复 {dropped_ind_dup:,} · code 与 ind/自身重复 {dropped_code_dup:,}"
          f" → code 独有 {len(code_only):,}")

    #: ② 镜像折叠（同一问答最多 MIRROR_KEEP 份）
    def collapse(rows, cap=0):
        cnt = collections.Counter()
        out = []
        for r in rows:
            k = key_of(r)
            if cnt[k] >= (cap or MIRROR_KEEP):
                continue
            cnt[k] += 1
            out.append(r)
        return out

    before = len(ind_out)
    ind_out = collapse(ind_out)
    code_only = collapse(code_only)
    print(f"  ② 镜像折叠：ind {before:,} → {len(ind_out):,}（-{before-len(ind_out):,}）"
          f" · code 独有 {len(code_only):,}")

    #: ③ 限额（按 tag 随机抽样到 cap，保留全部非超额 tag）
    def apply_caps(rows):
        by_tag = collections.defaultdict(list)
        for r in rows:
            by_tag[r.get("tag", "?")].append(r)
        out, report = [], {}
        for tag, rs in by_tag.items():
            cap = CAPS.get(tag)
            if cap and len(rs) > cap:
                report[tag] = (len(rs), cap)
                out.extend(rnd.sample(rs, cap))
            else:
                out.extend(rs)
        return out, report

    before = len(ind_out)
    ind_out, cap_report = apply_caps(ind_out)
    print(f"  ③ 限额：{before:,} → {len(ind_out):,} · 触发 {cap_report}")

    #: ④ 脱敏 id_regs
    n_des = 0
    for i, r in enumerate(ind_out):
        if str(r.get("tag", "")).startswith("id_regs"):
            ind_out[i] = desensitize(r)
            n_des += 1
    print(f"  ④ 脱敏 id_regs：{n_des:,} 条")

    #: ⑤ 合并新增
    for r in addons:
        k = key_of(r)
        if k in seen:
            continue
        seen.add(k)
        ind_out.append(r)
    print(f"  ⑤ 合并新增后 industrial 总计 {len(ind_out):,} 条")

    tags = collections.Counter(r.get("tag", "?") for r in ind_out)
    print("  tag top:", tags.most_common(8))
    lens = sorted(len(str(r.get("answer", ""))) for r in ind_out[:50000])
    print(f"  答案长度 p50 {lens[len(lens)//2]} · p90 {lens[int(len(lens)*0.9)]}")

    if not a.apply:
        print("\n（dry-run：未写文件）")
        return 0

    json.dump({"sft": ind_out}, open(OUT_IND, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"sft": code_only}, open(OUT_COD, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"industrial": len(ind_out), "code_unique": len(code_only),
               "caps": {k: list(v) for k, v in cap_report.items()},
               "desensitized_id_regs": n_des,
               "addons": len(addons), "tags": dict(tags)},
              open(OUT_MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n写出：\n  {OUT_IND}\n  {OUT_COD}\n  {OUT_MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
