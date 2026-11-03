"""CUAD + LEDGAR → 合同审阅 SFT（零 API 成本，答案是数据自带标注）。

两个数据集给的标注不同，转法也不同：

**CUAD**（510 份合同 / 13,000 条标注 / 41 类条款）
  · 有答案的 qa  → 「这段涉及哪类条款 + 原文该怎么看」
  · 无答案的 qa  → 「本段不涉及 X」的负样本（教模型别乱认）
**LEDGAR**（SEC 合同条款 80 万条 / 按条款类型）
  · 条款正文 + 标签 → 「这条属于什么条款」

两个都不改写原文，答案里引用的都是数据自带标注，所以**不会幻觉**。

    python _build_contract_sft.py --dir /root/autodl-tmp/dl/fin \
        --out /root/autodl-tmp/sft/contract_sft.jsonl --max-cuad 8000 --max-ledgar 40000
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

CLAUSE_ZH = {
    "Document Name": "文件名称", "Parties": "当事方", "Agreement Date": "协议日期",
    "Effective Date": "生效日期", "Expiration Date": "到期日", "Renewal Term": "续约期限",
    "Notice Period To Terminate Renewal": "不续约通知期", "Governing Law": "适用法律",
    "Most Favored Nation": "最惠国条款", "Non-Compete": "竞业限制",
    "Exclusivity": "排他性", "No-Solicit Of Customers": "禁止招揽客户",
    "Competitive Restriction Exception": "竞业限制例外", "No-Solicit Of Employees": "禁止挖角",
    "Non-Disparagement": "禁止贬损", "Termination For Convenience": "任意解除权",
    "Rofr/Rofo/Rofn": "优先权（ROFR/ROFO/ROFN）", "Change Of Control": "控制权变更",
    "Anti-Assignment": "禁止转让", "Revenue/Profit Sharing": "收入/利润分成",
    "Price Restrictions": "价格限制", "Minimum Commitment": "最低承诺量",
    "Volume Restriction": "数量限制", "IP Ownership Assignment": "知识产权归属",
    "Joint IP Ownership": "知识产权共有", "License Grant": "许可授予",
    "Non-Transferable License": "不可转让许可", "Affiliate License-Licensor": "关联方许可（许可方）",
    "Affiliate License-Licensee": "关联方许可（被许可方）", "Unlimited/All-You-Can-Eat-License": "无限量许可",
    "Irrevocable Or Perpetual License": "不可撤销/永久许可", "Source Code Escrow": "源代码托管",
    "Post-Termination Services": "终止后服务", "Audit Rights": "审计权",
    "Uncapped Liability": "责任无上限", "Cap On Liability": "责任上限",
    "Liquidated Damages": "违约金", "Warranty Duration": "保证期限",
    "Insurance": "保险", "Covenant Not To Sue": "不起诉承诺",
    "Third Party Beneficiary": "第三方受益人",
}


def zh(name: str) -> str:
    return CLAUSE_ZH.get(name, name)


def from_cuad(path: pathlib.Path, max_n: int) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows, pos, neg = [], 0, 0
    for doc in data.get("data", []):
        title = doc.get("title", "")
        for para in doc.get("paragraphs", []):
            ctx = para.get("context", "").strip()
            if len(ctx) < 300:
                continue
            for qa in para.get("qas", []):
                q = qa.get("question", "")
                m = re.search(r"related to \"?([^\"]+)\"? that should", q) or \
                    re.search(r"\"([^\"]+)\"", q)
                if not m:
                    continue
                clause = m.group(1).strip()
                answers = qa.get("answers") or []
                if answers and pos < max_n // 2:
                    quoted = "；".join(a.get("text", "")[:200] for a in answers[:3])
                    rows.append({
                        "prompt": f"审阅下面这段合同，判断它是否涉及「{zh(clause)}」条款，"
                                  f"并指出相关原文。\n\n合同片段：\n{ctx[:2500]}",
                        "answer": f"涉及「{zh(clause)}」条款。相关原文：\n{quoted}\n\n"
                                  f"审阅要点：确认该条款的表述是否明确、是否有对等义务、"
                                  f"是否约定了违反后果；表述模糊处建议补充具体标准或时限。",
                        "source": f"cuad:{title[:30]}", "tag": "contract_clause",
                        "reason": "CUAD 条款标注（原文摘录，未改写）",
                        "clause": zh(clause), "positive": True,
                    })
                    pos += 1
                elif not answers and neg < max_n // 4:
                    rows.append({
                        "prompt": f"审阅下面这段合同，它是否涉及「{zh(clause)}」条款？\n\n"
                                  f"合同片段：\n{ctx[:2000]}",
                        "answer": f"本段不涉及「{zh(clause)}」条款。\n"
                                  f"（判据：CUAD 标注中该类条款在本段无对应原文。）\n"
                                  f"注意：不要为不存在的条款编造义务或风险。",
                        "source": f"cuad:{title[:30]}", "tag": "contract_neg",
                        "reason": "CUAD 负样本（教模型别乱认条款）",
                        "clause": zh(clause), "positive": False,
                    })
                    neg += 1
                if pos >= max_n // 2 and neg >= max_n // 4:
                    break
    print(f"  CUAD: 正样本 {pos} · 负样本 {neg}")
    return rows


def ledgar_label_names(pf) -> list[str]:
    """LEDGAR 的 label 是整数 ID，名称藏在 parquet 表级元数据的 `huggingface` 字段里：
       {"info": {"features": {"label": {"names": ["Adjustments", ...]}}}}
    不做这步映射，生成出来的答案就是「属于「65」类条款」——错的。
    """
    md = pf.schema_arrow.metadata or {}
    raw = md.get(b"huggingface")
    if not raw:
        return []
    try:
        info = json.loads(raw.decode("utf-8", "replace"))
        return list(info["info"]["features"]["label"]["names"])
    except Exception:
        return []


def from_ledgar(path: pathlib.Path, max_n: int) -> list[dict]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(path))
    cols = pf.schema_arrow.names
    text_col = next((c for c in ("text", "provision", "sentence") if c in cols), None)
    label_col = next((c for c in ("label", "labels", "label_text") if c in cols), None)
    if text_col is None:
        print(f"  LEDGAR 列名不认识: {cols}")
        return []
    names = ledgar_label_names(pf)
    print(f"  LEDGAR 标签名 {len(names)} 个（来自 parquet 元数据）")
    rows = []
    for batch in pf.iter_batches(batch_size=4096, columns=[c for c in (text_col, label_col) if c]):
        for r in batch.to_pylist():
            t = str(r.get(text_col) or "").strip()
            lab = r.get(label_col) if label_col else ""
            if len(t) < 60 or lab in (None, ""):
                continue
            if isinstance(lab, list):
                lab = lab[0] if lab else ""
            #: 整数 ID → 名称
            if isinstance(lab, int) and 0 <= lab < len(names):
                lab = names[lab]
            lab = str(lab)
            rows.append({
                "prompt": f"这是合同中的一条条款，判断它属于哪一种条款类型？\n\n{t[:1500]}",
                "answer": f"属于「{zh(lab)}」类条款（原类目 {lab}）。\n\n"
                          f"审阅要点：先确认它约束的是哪一方、履行标准是否可衡量、"
                          f"违反后的后果是否对等；再对照主合同其他条款看是否冲突。",
                "source": "ledgar", "tag": "contract_type",
                "reason": "LEDGAR 条款类型标注",
                "clause": zh(lab), "positive": True,
            })
            if len(rows) >= max_n:
                break
        if len(rows) >= max_n:
            break
    print(f"  LEDGAR: {len(rows)} 条")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/root/autodl-tmp/dl/fin")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/contract_sft.jsonl")
    ap.add_argument("--max-cuad", type=int, default=8000)
    ap.add_argument("--max-ledgar", type=int, default=40000)
    a = ap.parse_args()

    d = pathlib.Path(a.dir)
    rows = []
    cuad = d / "CUAD_v1.json"
    if cuad.is_file():
        rows += from_cuad(cuad, a.max_cuad)
    for p in d.glob("ledgar_train*.parquet"):
        rows += from_ledgar(p, a.max_ledgar)

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = sorted(len(r["answer"]) for r in rows) if rows else [0]
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))]
    print(f"\n合计 {len(rows):,} 条 · 答案 p50 {p(.5)} / p90 {p(.9)} 字")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
