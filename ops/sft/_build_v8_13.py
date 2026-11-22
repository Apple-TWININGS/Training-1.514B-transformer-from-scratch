# -*- coding: utf-8 -*-
"""v8.13 = v8.12 + 书信 + 情商选择 + 错题本 + **从 v4plus 底座里挑出来的「会说话」数据**

为什么要从 v4plus 那版挖（2026-11-22 对比结论）：
  v3_195k（v4/v4plus 的底座）里 `eq_safety` 13,663 条，其中 **77%（10,571 条）是情绪回应训练**：
      「妻子说：“加班到十点回家还要做饭，真的撑不住了。”请用第二人称回应她的（无力），
        并建议对方（坐下），30–120 字。」
  答案是短、具体、带一个可做的动作、不引法条、不甩机构——这正是今天那批怪话缺的东西。
  而 v8.12 里没有这类数据（api_eq_* 是整段安慰，没有"第二人称+动作+字数"的约束）。

取舍（只挑能用的，不整块搬）：
  ✅ eq_safety 情绪回应型  → 抽 6,000（去掉安全劝阻型 1,861）
  ✅ biz（职场/文书语气）  → 抽 3,000
  ❌ law（法条 Q&A）      → 不要，它是"法条污染"的源头（弟弟去世那道题就是被它带走的）
  ❌ novel（网文续写）     → 不要，戏剧腔
  ❌ persona（夜神月人设）  → 不要，跟陈深人设冲突
  ❌ notes（课程笔记）     → 不要，会加重列表化
  另：`api_gb_catalog` 从 30,000 压到 15,000（"GB/T xxxx 是什么"占 10%，让位给"说话"）

用法：python ops/sft/_build_v8_13.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

BASE = pathlib.Path("/root/autodl-tmp/sft/v8_10.jsonl")
LETTERS = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/书信-20261122.jsonl")
EQ = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/情商选择-20261122.jsonl")
EQ2 = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/情商选择2-20261122.jsonl")
EQ3 = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/情商选择3-20261122.jsonl")
EQ4 = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/情商选择4-20261122.jsonl")
GREET = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/寒暄-20261122.jsonl")
SELFCAP = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/能力自述-20261122.jsonl")
ERRBOOK = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/错题本-20261122.jsonl")
V3 = pathlib.Path("/root/autodl-tmp/sft/v3_195k.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_13.jsonl")

LETTER_X = 2
GB_CAP = 15_000          # api_gb_catalog 上限
NOVEL_CAP = 400          # 小说对白从 5,000 砍到 400（它把「你好」带成戏剧腔）
EQSAFE_CAP = 6_000       # 情绪回应型上限
BIZ_CAP = 3_000          # 职场文书语气上限

EMP = re.compile(r"第二人称|回应(他|她)|安慰(他|她)")
REF = re.compile(r"不能帮|违法|报警|投诉|仲裁|个人信息|12333|劳动监察")


def main() -> None:
    out: list[dict] = []
    seen_q: set[str] = set()
    seen_doc: set[str] = set()
    n_drop = n_doc = n_gb = n_novel = 0

    for line in BASE.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        tag = str(r.get("tag") or "")
        if tag.startswith("doc_write"):
            k = a[:60]
            if k in seen_doc:
                n_drop += 1
                continue
            seen_doc.add(k)
            n_doc += 1
        if tag in ("novel_dialog", "novel_slice"):
            n_novel += 1
            if n_novel > NOVEL_CAP:
                continue
        if tag == "api_gb_catalog":
            n_gb += 1
            if n_gb > GB_CAP:
                continue
        h = hashlib.sha1(q.encode()).hexdigest()
        if h in seen_q:
            continue
        seen_q.add(h)
        out.append({"prompt": q, "answer": a, "tag": tag})

    # ── 从 v4plus 底座里挑「会说话」的数据 ─────────────────────────
    n_eqsafe = n_biz = 0
    if V3.is_file():
        for line in V3.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            tag = str(r.get("tag") or "")
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            take = False
            new_tag = tag
            if tag == "eq_safety" and n_eqsafe < EQSAFE_CAP:
                if EMP.search(q) and not REF.search(a):
                    take, new_tag = True, "eq_empathy"
                    n_eqsafe += 1
            elif tag == "biz" and n_biz < BIZ_CAP:
                #: v3 的 biz 里混着大把「GB/T xxxx 是什么标准」的查表题，那不是"会说话"，剔掉
                if not re.search(r"GB/?T?\s*\d|是什么标准|什么时候开始实施", q):
                    take, new_tag = True, "biz_carry"
                    n_biz += 1
            if not take:
                continue
            h = hashlib.sha1(q.encode()).hexdigest()
            if h in seen_q:
                continue
            seen_q.add(h)
            out.append({"prompt": q, "answer": a, "tag": new_tag})

    # ── 书信 / 情商选择 / 错题本 ──────────────────────────────────
    n_letter = 0
    if LETTERS.is_file():
        letters = [json.loads(l) for l in LETTERS.open(encoding="utf-8") if l.strip()]
        for _ in range(LETTER_X):
            for r in letters:
                h = hashlib.sha1(r["prompt"].encode()).hexdigest()
                if h in seen_q:
                    continue
                seen_q.add(h)
                out.append({"prompt": r["prompt"], "answer": r["answer"], "tag": r["tag"]})
                n_letter += 1

    n_eq = 0
    for fp in (EQ, EQ2, EQ3, EQ4, ERRBOOK, GREET, SELFCAP):
        if not fp.is_file():
            continue
        for line in fp.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            #: 寒暄块同一个问法有多条自然答法，按「问+答」去重，不然只会剩 60 多条
            key = r["prompt"] + r["answer"] if r.get("tag") == "greeting" else r["prompt"]
            h = hashlib.sha1(key.encode()).hexdigest()
            if h in seen_q:
                continue
            seen_q.add(h)
            out.append({"prompt": r["prompt"], "answer": r["answer"], "tag": r["tag"]})
            n_eq += 1

    toks = sum(len(str(r["prompt"])) + len(str(r["answer"])) for r in out) / 1.6
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"doc_write 去重：丢 {n_drop}，留 {n_doc}")
    print(f"api_gb_catalog：保留前 {min(n_gb, GB_CAP):,}（原 {n_gb:,}）")
    print(f"novel_slice 保留 {min(n_novel, NOVEL_CAP):,}（原 {n_novel:,}）")
    print(f"eq_empathy（情绪回应训练）：{n_eqsafe:,}")
    print(f"biz_carry（职场文书）：{n_biz:,}")
    print(f"书信：{n_letter} · 情商选择 + 错题本：{n_eq}")
    print(f"\n合计 {len(out):,} 条 · {toks/1e6:.1f}M token · 打包 1 遍 = {int(toks/8192):,} 步")
    print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
