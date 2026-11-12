# -*- coding: utf-8 -*-
"""构建专业版 / 通用版 SFT（v2，按用户口径修正）

用户口径（2026-11-12 二修）：
  · **通用版不能是"纯唯一"** —— 它必须有完整通识能力
  · 通用版 = 通识 + **代码更多 + 工具调用更多**，法律/专业更少，**不含印尼语**
  · 专业版 = 通识 + 法律合规更厚（含印尼语业务数据），代码少
  · 两版条数接近

与上一版的差别：
  · 通用版剔除印尼语（`id_regs` + 印尼语启发式检测）
  · 通用版法律 30k（上一版 55k）
  · 通用版工具类**全量保留**（专业版只留一半）
  · 两版共用同一份"通识底座"，所以通识能力天然一致

产物：
  /root/autodl-tmp/sft/sft_pro_v2.json
  /root/autodl-tmp/sft/sft_general_v2.json
  /root/autodl-tmp/sft/sft_two_versions_manifest_v2.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re

IND = "/root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json"
COD = "/root/autodl-tmp/sft/pair_code_fmt.json"
ADDON = ["/root/autodl-tmp/sft/format_5k.json", "/root/autodl-tmp/sft/honest_6k.json"]
OUT_PRO = "/root/autodl-tmp/sft/sft_pro_v2.json"
OUT_GEN = "/root/autodl-tmp/sft/sft_general_v2.json"
OUT_MAN = "/root/autodl-tmp/sft/sft_two_versions_manifest_v2.json"

CAPS = {"cot_math": 60_000, "medical": 20_000}
LAW_PRO, LAW_GEN = 80_000, 45_000
CODE_PRO = 10_000
LAW_TPL = re.compile(r"^(是的[，,]?\s*)?(根据|依据|按照)《[^》]+》")
CODE_TAGS = ("code", "code_impl", "debug", "code_debug")
ID_WORDS = re.compile(r"\b(yang|dan|untuk|dengan|tidak|adalah|pada|dari|dalam|akan|telah)\b", re.I)
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\d)(?:\+62|0)8\d{7,11}(?!\d)")
PERSON_EN = re.compile(r"\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")


def key_of(r):
    return hashlib.sha1((str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode()).hexdigest()


def is_id_lang(r):
    """印尼语判定：tag 是 id_regs，或答案里印尼语功能词 ≥4 个。"""
    if str(r.get("tag", "")).startswith("id_regs"):
        return True
    return len(ID_WORDS.findall(str(r.get("answer", ""))[:400])) >= 4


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


def is_tool(r):
    t = str(r.get("tag", ""))
    return t.startswith("tool_") or t.startswith("loop_")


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

    #: 全局去重（同一条问答只留一份 —— 重复 3–4 份不会带来新信息，只让模型过度记忆它）
    seen, uniq, dup = set(), [], 0
    for r in ind + cod + addons:
        k = key_of(r)
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        uniq.append(r)
    print(f"  去重：{len(ind)+len(cod)+len(addons):,} → {len(uniq):,}（重复 {dup:,}）")

    law_all = [r for r in uniq if is_law(r)]
    code_all = [r for r in uniq if is_code(r)]
    rest = [r for r in uniq if not is_law(r) and not is_code(r)]

    #: 通识底座：非 law / 非 code，cot_math 与 medical 限额
    by_tag = collections.defaultdict(list)
    for r in rest:
        by_tag[r.get("tag", "?")].append(r)
    base = []
    for tag, rs in by_tag.items():
        cap = CAPS.get(tag)
        base.extend(rnd.sample(rs, cap) if cap and len(rs) > cap else rs)
    tool_base = [r for r in base if is_tool(r)]
    print(f"  通识底座 {len(base):,}（其中工具类 {len(tool_base):,}）"
          f" · law {len(law_all):,} · code {len(code_all):,}")

    law_div = [r for r in law_all if not LAW_TPL.match(str(r.get("answer", "")).strip())]
    law_tpl = [r for r in law_all if LAW_TPL.match(str(r.get("answer", "")).strip())]
    rnd.shuffle(law_div)
    rnd.shuffle(law_tpl)

    def take_law(n, exclude_id=False):
        pool = law_div + law_tpl
        if exclude_id:
            pool = [r for r in pool if not is_id_lang(r)]
        return pool[:n]

    rnd.shuffle(code_all)

    #: 专业版：底座 + 法律 80k（含印尼）+ 代码 10k + 工具全部
    pro = list(base) + take_law(LAW_PRO) + code_all[:CODE_PRO]
    #: 通用版：底座（剔除印尼语）+ 法律 30k（无印尼）+ 代码全部 + 工具全部（已在底座）
    base_gen = [r for r in base if not is_id_lang(r)]
    gen = base_gen + take_law(LAW_GEN, exclude_id=True) + code_all
    for rs in (pro, gen):
        rnd.shuffle(rs)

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
        tool = sum(v for k, v in tags.items() if k.startswith(("tool_", "loop_")))
        idn = sum(1 for r in rs if is_id_lang(r))
        print(f"  {name}: {len(rs):,} 条 · law {law:,}（{100*law/len(rs):.1f}%）"
              f" · code {code:,}（{100*code/len(rs):.1f}%）"
              f" · tool {tool:,}（{100*tool/len(rs):.1f}%）· 印尼语 {idn:,}")
        print(f"    top tags: {tags.most_common(6)}")
        return {"n": len(rs), "law": law, "code": code, "tool": tool,
                "indonesian": idn, "tags": dict(tags)}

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
