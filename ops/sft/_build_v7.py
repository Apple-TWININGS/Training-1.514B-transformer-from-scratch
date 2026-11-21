# -*- coding: utf-8 -*-
"""构建 v7 训练集：v6c 干净集 + 领域增强 + 常识库 QA + 知识注入（2026-11-20）

设计目标：**soft_v5 的领域配方 + V6d 的干净配比**，用在 75% 基座上。

组成（可调）：
  base    v6c.jsonl（254,810，长答 1×、知识桶 45k）      ×1
  domain  演示领域集（654 行，OSS/象屿）                  ×3
  gk      常识库 807 条 → QA 对                           ×2
  inject  知识注入（p=0 题 + 题库标准答案）               ×2（可选）

用法（在 021 上跑）：
  python ops/sft/_build_v7.py \
      --base /root/autodl-tmp/sft/v6c.jsonl \
      --domain /root/autodl-tmp/sft/demo_domain.jsonl \
      --gk web/demo-chat/gk.json \
      --inject /root/autodl-tmp/sft/know_inject.jsonl \
      --out /root/autodl-tmp/sft/v7.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random


def read_jsonl(p: pathlib.Path) -> list[dict]:
    if not p or not p.exists():
        return []
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def gk_pairs(gk_path: pathlib.Path) -> list[dict]:
    d = json.loads(gk_path.read_text(encoding="utf-8"))
    pairs = []
    for e in d.get("entries", []):
        al = (e.get("aliases") or [])
        if not al or not e.get("a"):
            continue
        q = al[0]
        pairs.append({"tag": "gk", "prompt": f"问：{q}\n答：", "answer": e["a"]})
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--domain")
    ap.add_argument("--gk", default="web/demo-chat/gk.json")
    ap.add_argument("--inject")
    ap.add_argument("--domain-rep", type=int, default=3)
    ap.add_argument("--gk-rep", type=int, default=2)
    ap.add_argument("--inject-rep", type=int, default=2)
    ap.add_argument("--know-extra", type=int, default=10000,
                    help="额外上采样知识样本条数（防知识占比被挤压）")
    ap.add_argument("--val-rows", type=int, default=2000,
                    help="留出的验证集行数（从训练集剔除）")
    ap.add_argument("--val-out", default="", help="验证集输出路径（给了才切）")
    ap.add_argument("--tool-rep", type=float, default=2.0,
                    help="工具类样本上采样倍数（tool / tool_json）")
    ap.add_argument("--safety-rep", type=float, default=2.0,
                    help="安全拒答样本上采样倍数（danger_refuse2 / eq_safety / refusal）")
    ap.add_argument("--en-rep", type=float, default=1.0,
                    help="英文样本上采样倍数（english_vocab / english_grammar / english_qa 统一）")
    ap.add_argument("--en-vocab-rep", type=float, default=0.0,
                    help=">0 时单独指定 english_vocab 倍数")
    ap.add_argument("--en-grammar-rep", type=float, default=0.0,
                    help=">0 时单独指定 english_grammar 倍数")
    ap.add_argument("--en-qa-rep", type=float, default=0.0,
                    help=">0 时单独指定 english_qa 倍数")
    ap.add_argument("--en-file", default="",
                    help="额外英文 QA 文件（jsonl，字段 prompt/answer），如 Dolly 生成的 english_qa_dolly.jsonl")
    ap.add_argument("--en-file-rep", type=float, default=1.0,
                    help="额外英文 QA 文件的上采样倍数")
    ap.add_argument("--code-rep", type=float, default=1.2,
                    help="代码样本上采样倍数（code_exec / code_bank300 / code_textbook）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = read_jsonl(pathlib.Path(a.base))
    domain = read_jsonl(pathlib.Path(a.domain)) if a.domain else []
    inject = read_jsonl(pathlib.Path(a.inject)) if a.inject else []
    gk = gk_pairs(pathlib.Path(a.gk)) if a.gk else []

    rows = []
    #: 知识补充：把知识桶抬回 16% 以上，避免被代码/工具挤压
    know_pool = [r for r in base if r.get("tag") in ("know", "know_inject")]
    if a.know_extra and know_pool:
        rows_know_extra = random.Random(5).sample(know_pool, min(a.know_extra, len(know_pool)))
        base = base + rows_know_extra
        print(f"知识补充：+{len(rows_know_extra)}")
    #: 工具类上采样：格式敏感任务需要更高占比
    def _upsample(rows, tags, rep, seed):
        pool = [r for r in rows if r.get("tag") in tags]
        extra = int(len(pool) * max(0.0, rep - 1.0))
        if extra and pool:
            return rows + random.Random(seed).sample(pool, min(extra, len(pool))), len(pool), extra
        return rows, len(pool), 0

    base, n_tool, add_tool = _upsample(base, ("tool", "tool_json"), a.tool_rep, 7)
    base, n_safe, add_safe = _upsample(base, ("danger_refuse2", "eq_safety", "refusal"), a.safety_rep, 11)
    #: 英文：可统一（--en-rep）或按 tag 单独指定（v8 用 qa 更高）
    if a.en_vocab_rep or a.en_grammar_rep or a.en_qa_rep:
        for tag, rep, seed in (("english_vocab", a.en_vocab_rep or a.en_rep, 13),
                               ("english_grammar", a.en_grammar_rep or a.en_rep, 17),
                               ("english_qa", a.en_qa_rep or a.en_rep, 19)):
            base, n_e, add_e = _upsample(base, (tag,), rep, seed)
            print(f"英文 {tag}: {n_e} → +{add_e}")
        n_en, add_en = 0, 0
    else:
        base, n_en, add_en = _upsample(base, ("english_vocab", "english_grammar", "english_qa"), a.en_rep, 13)
    #: 额外英文 QA 文件（Dolly 生成）
    if a.en_file:
        extra_en = [json.loads(l) for l in pathlib.Path(a.en_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        rep = max(1.0, a.en_file_rep)
        rows_extra = extra_en * int(round(rep))
        base = base + rows_extra
        print(f"额外英文 QA {len(extra_en)} 条 ×{rep} = {len(rows_extra)}")
    base, n_code, add_code = _upsample(base, ("code_exec", "code_bank300", "code_textbook", "code_repo"), a.code_rep, 13)
    print(f"工具 {n_tool} → +{add_tool} · 安全 {n_safe} → +{add_safe} · 代码 {n_code} → +{add_code}")
    rows += base
    rows += domain * a.domain_rep
    rows += gk * a.gk_rep
    rows += inject * a.inject_rep
    random.Random(20261120).shuffle(rows)

    #: 留出验证集（1 epoch 时要能看 train/val 是否分叉）
    val_rows = []
    if a.val_out and a.val_rows > 0 and len(rows) > a.val_rows * 2:
        rnd = random.Random(99)
        idx = set(rnd.sample(range(len(rows)), a.val_rows))
        val_rows = [rows[i] for i in idx]
        rows = [r for i, r in enumerate(rows) if i not in idx]
        pathlib.Path(a.val_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.val_out, "w", encoding="utf-8") as f:
            for r in val_rows:
                f.write(json.dumps(r, ensure_ascii=False) + chr(10))
        print(f"验证集 {len(val_rows)} 行 → {a.val_out}")

    cnt = collections.Counter(r.get("tag", "?") for r in rows)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"v7 总行数 {len(rows)} → {a.out}")
    print(f"  base   {len(base):>7} ×1")
    print(f"  domain {len(domain):>7} ×{a.domain_rep}")
    print(f"  gk     {len(gk):>7} ×{a.gk_rep}")
    print(f"  inject {len(inject):>7} ×{a.inject_rep}")
    print("  tag 分布（前 12）:", cnt.most_common(12))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
