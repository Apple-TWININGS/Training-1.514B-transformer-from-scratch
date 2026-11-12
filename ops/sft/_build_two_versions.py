# -*- coding: utf-8 -*-
"""构建两个 SFT 版本：专业版 / 通用版（2026-11-12 按用户口径重做）

用户口径：
  · 两版的**通识能力接近**，差别只在「一个代码稍多、一个法律合规稍多」
  · **两边条数不要差太多**

做法：先建一个共享底座（通识），再各自加一勺：
  底座  = 工业版（去重、cot_math ≤60k、medical ≤20k、id_regs 脱敏）+ 新增格式/诚实
  专业版 = 底座 + 法律合规 120,000（优先非模板答案，模板答案补齐）
  通用版 = 底座 + 代码（唯一集全部）+ 法律合规 40,000

产物：
  /root/autodl-tmp/sft/sft_pro_v1.json        （专业版）
  /root/autodl-tmp/sft/sft_general_v1.json    （通用版）
  /root/autodl-tmp/sft/sft_two_versions_manifest.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re

IND = "/root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json"   #: 原始（含全部 212,994 法条）
COD = "/root/autodl-tmp/sft/pair_code_fmt.json"
ADDON = ["/root/autodl-tmp/sft/format_5k.json", "/root/autodl-tmp/sft/honest_6k.json"]
OUT_PRO = "/root/autodl-tmp/sft/sft_pro_v1.json"
OUT_GEN = "/root/autodl-tmp/sft/sft_general_v1.json"
OUT_MAN = "/root/autodl-tmp/sft/sft_two_versions_manifest.json"

CAPS = {"cot_math": 60_000, "medical": 20_000}
LAW_PRO, LAW_GEN = 80_000, 55_000
CODE_PRO = 10_000          #: 专业版少放代码；通用版放全部唯一代码
LAW_TPL = re.compile(r"^(是的[，,]?\s*)?(根据|依据|按照)《[^》]+》")
CODE_TAGS = ("code", "code_impl", "debug", "code_debug")
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\d)(?:\+62|0)8\d{7,11}(?!\d)")
PERSON_EN = re.compile(r"\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")


def key_of(r):
    return hashlib.sha1((str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode()).hexdigest()


def desensitize(r):
    r = dict(r)
    for k in ("prompt", "answer"):
        if k in r:
            s = str(r[k])
            s = EMAIL.sub("[邮箱]", s)
            s = PHONE.sub("[电话]", s)
            s = PERSON_EN.sub(lambda m: m.group(1)[0] + "*** " + m.group(2)[0] + "***", s)
            r[k] = s
    return r


def load(p):
    d = json.load(open(p, encoding="utf-8"))
    return d["sft"] if isinstance(d, dict) and "sft" in d else d


def is_code(r):
    return str(r.get("tag", "")) in CODE_TAGS


def is_law(r):
    return str(r.get("tag", "")).startswith("law_qa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--seed", type=int, default=20261112)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    ind, cod = load(IND), load(COD)
    addons = []
    for p in ADDON:
        if os.path.isfile(p):
            addons.extend(load(p))
    print(f"输入：工业 {len(ind):,} · 代码 {len(cod):,} · 新增 {len(addons):,}")

    #: 全局去重
    seen, uniq = set(), []
    dup = 0
    for r in ind + cod:
        k = key_of(r)
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        uniq.append(r)
    for r in addons:
        k = key_of(r)
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        uniq.append(r)
    print(f"  去重：{len(ind)+len(cod)+len(addons):,} → {len(uniq):,}（重复 {dup:,}）")

    #: 拆桶
    law_all = [r for r in uniq if is_law(r)]
    code_all = [r for r in uniq if is_code(r)]
    #: 工业版自带的 code_impl 去重时已并入 uniq，但随后被 rest 排除，这里补回来
    have = {key_of(r) for r in code_all}
    for r in ind:
        if is_code(r):
            k = key_of(r)
            if k not in have:
                have.add(k)
                code_all.append(r)
    rest = [r for r in uniq if not is_law(r) and not is_code(r)]
    #: 底座：非 law、非 code，且 cot_math / medical 限额
    by_tag = collections.defaultdict(list)
    for r in rest:
        by_tag[r.get("tag", "?")].append(r)
    base = []
    for tag, rs in by_tag.items():
        cap = CAPS.get(tag)
        base.extend(rnd.sample(rs, cap) if cap and len(rs) > cap else rs)
    print(f"  底座 {len(base):,}（law {len(law_all):,} · code {len(code_all):,} 单列）")

    #: 法律：优先非模板
    law_div = [r for r in law_all if not LAW_TPL.match(str(r.get("answer", "")).strip())]
    law_tpl = [r for r in law_all if LAW_TPL.match(str(r.get("answer", "")).strip())]
    rnd.shuffle(law_div)
    rnd.shuffle(law_tpl)

    def take_law(n):
        if len(law_div) >= n:
            return law_div[:n]
        return law_div + law_tpl[: n - len(law_div)]

    #: 代码：唯一集已去重，直接取
    rnd.shuffle(code_all)

    pro = base + take_law(LAW_PRO) + code_all[:CODE_PRO]
    gen = base + take_law(LAW_GEN) + code_all
    for rs in (pro, gen):
        rnd.shuffle(rs)

    #: id_regs 脱敏（两版都做）
    n_des = 0
    for rs in (pro, gen):
        for i, r in enumerate(rs):
            if str(r.get("tag", "")).startswith("id_regs"):
                rs[i] = desensitize(r)
                n_des += 1

    def summary(name, rs):
        tags = collections.Counter(r.get("tag", "?") for r in rs)
        law = sum(v for k, v in tags.items() if k.startswith("law_qa"))
        code = sum(v for k, v in tags.items() if k in CODE_TAGS)
        print(f"  {name}: {len(rs):,} 条 · law {law:,}（{100*law/len(rs):.1f}%）"
              f" · code {code:,}（{100*code/len(rs):.1f}%）")
        print(f"    top tags: {tags.most_common(6)}")
        return {"n": len(rs), "law": law, "code": code, "tags": dict(tags)}

    print("\n两版形状：")
    sp = summary("专业版", pro)
    sg = summary("通用版", gen)

    if not a.apply:
        print("\n（dry-run，未写文件）")
        return 0
    json.dump({"sft": pro}, open(OUT_PRO, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"sft": gen}, open(OUT_GEN, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"pro": sp, "general": sg, "desensitized_id_regs": n_des,
               "caps": CAPS, "law_pro": LAW_PRO, "law_gen": LAW_GEN,
               "code_pro": CODE_PRO},
              open(OUT_MAN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n写出：\n  {OUT_PRO}\n  {OUT_GEN}\n  {OUT_MAN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
