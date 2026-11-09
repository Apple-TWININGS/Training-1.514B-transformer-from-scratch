# -*- coding: utf-8 -*-
"""按「一个通用桶 + 两个版本」的架构造数据（用户 2026-11-08 定稿）。

架构（用户原话）：
  「希望就是 SFT 有一个通用桶；专业版也会代码、TOOLCALL；代码版也会通用和少量专业知识；
    但是训练的量不一样罢了；其他都用一样的就好；然后代码那一版还会写小说」

  通用桶  = 除「专业增量」以外的全部：法律/数学/百科/医疗/心理/工具/k12/法典/长文/基础代码…
  工业版  = 通用桶 100% + 制度/工艺 + 办公任务
  代码版  = 通用桶 60%（**所有域都保留**，只是量小）+ 代码 ×3 + 少量制度 + 小说续写

为什么代码版的通用桶降采到 60%：通用桶本身 57 万条已偏多（SFT 过 20 万边际收益递减），
降到 60% 几乎无损，同时把腾出的份额给代码，代码份额从 2.7% 提到约 12-15%。

输出：
  /root/autodl-tmp/sft/pair_universal.json   通用桶
  /root/autodl-tmp/sft/pair_industrial_v1.json
  /root/autodl-tmp/sft/pair_code_v3.json
"""
import json
import pathlib
import random
from collections import Counter, defaultdict

SFT = pathlib.Path("/root/autodl-tmp/sft")
BASE = SFT / "pair_v9_clean5.json"
CODEGAP = SFT / "code_gaps.jsonl"
OFFICE = [SFT / "office_doc_polish_revise.jsonl", SFT / "office_contract_summary_translate_retrieval.jsonl",
          SFT / "office_doc_contract.jsonl"]
PSYCH = SFT / "psych.jsonl"
NOVEL = SFT / "novel_cont_docx.jsonl"
TECH = [SFT / "novel_cont_docx_tech.jsonl"]

CODE_TAGS = ("code_impl", "code", "code_zh", "debug", "code_ml", "code_explain",
             "code_refactor", "code_algo")
SPEC_TAGS = ("internal", "internal_v2")          #: 制度/工艺 = 专业增量
OFFICE_TAGS = ("office_doc", "office_polish", "office_revise", "office_contract",
               "office_summary", "office_translate", "office_retrieval")
CODE_MULT = 3
UNIV_KEEP = 0.60          #: 代码版里通用桶的保留比例

rng = random.Random(20261114)


def load_jsonl(p):
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    d = json.loads(BASE.read_text(encoding="utf-8"))
    it = d["sft"] if isinstance(d, dict) else d

    #: ── 拼出增量块 ──
    office = []
    for p in OFFICE:
        x = load_jsonl(p)
        if x:
            print("  办公 %-58s %d 条" % (p.name, len(x)))
        office.extend(x)
    psych = load_jsonl(PSYCH)
    novel = load_jsonl(NOVEL)
    tech = []
    for p in TECH:
        tech.extend(load_jsonl(p))
    gaps = [g for g in load_jsonl(CODEGAP)]

    spec = [x for x in it if x.get("tag") in SPEC_TAGS]
    #: 通用桶里**排除代码**：代码由下面的「代码 ×3」块单独负责，
    #: 否则同一批代码会在「通用桶 60%」和「代码块」里各算一次（3× 变成 3.83×）。
    universal = [x for x in it if x.get("tag") not in SPEC_TAGS
                 and x.get("tag") not in CODE_TAGS]

    #: ── 通用桶：合并新生成的心理/技术写作，并按 tag 打散 ──
    univ = universal + psych + tech
    print("\n通用桶 %d 条（含心理 %d · 技术写作 %d）" % (len(univ), len(psych), len(tech)))
    print("制度/工艺 %d · 办公 %d · 小说 %d · 新代码 %d"
          % (len(spec), len(office), len(novel), len(gaps)), flush=True)

    #: 代码基础块（不放大）：工业版要「也会代码」，所以它拿 ×1；代码版拿 ×3。
    code_base = [x for x in it if x.get("tag") in CODE_TAGS] + gaps

    #: ── 工业版 ──
    #: 用 `univ`（= 通用桶 + 新心理 + 技术写作），不能只用 `universal`，
    #: 否则新生成的 2,000 条心理学不会进工业版。
    ind = univ + code_base + spec + office
    rng.shuffle(ind)
    (SFT / "pair_industrial_v1.json").write_text(
        json.dumps({"sft": ind}, ensure_ascii=False), encoding="utf-8")

    #: ── 代码版：通用桶降采 60%（按 tag 等比，域不丢）+ 代码 ×3 + 制度 + 小说 ──
    by = defaultdict(list)
    for x in univ:
        by[x.get("tag", "?")].append(x)
    univ_small = []
    for t, xs in by.items():
        n = int(len(xs) * UNIV_KEEP)
        univ_small.extend(xs if n >= len(xs) else rng.sample(xs, max(n, 1)))

    code_u = [x for x in it if x.get("tag") in CODE_TAGS] + gaps
    code = []
    for _ in range(CODE_MULT):
        code.extend(code_u)
    #: 用户 2026-11-08：代码版**不带制度/工艺**（那是工业版的专业增量）
    cde = univ_small + code + novel
    rng.shuffle(cde)
    (SFT / "pair_code_v3.json").write_text(
        json.dumps({"sft": cde}, ensure_ascii=False), encoding="utf-8")

    #: ── 报告 ──
    def rep(name, rows):
        tot = len(rows)
        c = Counter(x.get("tag") for x in rows)
        print("\n=== %s：%d 条 ===" % (name, tot))
        for label, tags in (
                ("代码", CODE_TAGS),
                ("小说续写", ("novel_cont",)),
                ("办公任务", OFFICE_TAGS),
                ("制度/工艺", SPEC_TAGS),
                ("法律", ("law_qa",)),
                ("数学", ("cot_math",)),
                ("医疗", ("medical",)),
                ("百科", tuple(t for t in c if t.startswith("baike_") or t == "kb_baike")),
                ("心理", ("kb_psy", "psych_concept", "psych_org", "psych_myth")),
                ("工具调用", tuple(t for t in c if t.startswith("tool_"))),
                ("k12", ("k12",)),
                ("法典", ("id_regs",)),
        ):
            n = sum(c.get(t, 0) for t in tags)
            print("  %-10s %7d  %5.2f%%" % (label, n, 100 * n / tot))
        return c

    rep("工业版", ind)
    rep("代码版", cde)
    print("\n写出：pair_industrial_v1.json / pair_code_v3.json")


if __name__ == "__main__":
    main()
