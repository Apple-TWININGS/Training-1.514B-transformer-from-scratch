# -*- coding: utf-8 -*-
"""把「文书类问答」编码成预训练桶 instr_seed3（2026-11-22，用户批准）

来源：v8_5b.jsonl 里的 doc_write 块（真实文书 1,440 条 + 手写模板 80 条）+ 500M ms5 的 680 条
格式与 instr_seed2 一致：`问：…\\n答：…\\n` + EOS(1)，uint16
上采样到 ~6M token（否则在 65M 的 instr_seed 池里会被稀释到看不见）
产物：corpus-v21/instr_seed3/instr_seed3-000.bin + state.json（随后 scp 到 002）
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
V85B = pathlib.Path("/root/autodl-tmp/sft/v8_5b.jsonl")
MS5 = pathlib.Path("/root/autodl-tmp/sft/arms500/arm_B200k_ms5.json")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/instr_seed3")
TARGET = 6_000_000
EOS = 1

DOC_KEYS = ("写一封", "写封信", "写一封邮件", "帮我写封", "起草", "拟一份", "拟一封", "写一份",
            "写一段公告", "写个通知", "写一份通知", "邀请函", "感谢信", "致辞", "公函", "请假条",
            "会议纪要", "求职信", "道歉信")


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()

    #: ① v8.5b 的 doc_write 块
    with V85B.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("tag") != "doc_write":
                continue
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            k = (q + a)[:200]
            if k in seen:
                continue
            seen.add(k)
            rows.append((q, a))
    print(f"v8.5b doc_write: {len(rows)} 条")

    #: ② 500M ms5 的文书类
    n0 = len(rows)
    if MS5.exists():
        for r in json.loads(MS5.read_text(encoding="utf-8"))["sft"]:
            q = str(r.get("prompt") or "")
            if "可用工具" in q or not any(k in q for k in DOC_KEYS):
                continue
            a = str(r.get("answer") or "")
            k = (q + a)[:200]
            if k in seen or len(a) < 40:
                continue
            seen.add(k)
            rows.append((q, a))
    print(f"ms5 文书: +{len(rows)-n0} 条 · 合计 {len(rows)} 条")

    #: ③ 竖式（9,783 条，逐位算术过程）——这是「337+485 算错」的对症料
    n1 = len(rows)
    VERT = pathlib.Path("/root/autodl-tmp/scratch_vertical.jsonl")
    if VERT.exists():
        for line in VERT.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            k = (q + a)[:200]
            if k in seen:
                continue
            seen.add(k)
            rows.append((q, a))
    print(f"竖式: +{len(rows)-n1} 条 · 合计 {len(rows)} 条")

    #: ④ 编码（每行编一遍算 token，再定上采样倍数：文书 ×14、竖式 ×2）
    encoded_docs, encoded_vert = [], []
    for idx, (q, a) in enumerate(rows):
        txt = f"问：{q}\n答：{a}\n"
        ids = tok.encode(txt).ids + [EOS]
        if 8 <= len(ids) <= 4000:
            (encoded_vert if idx >= n1 else encoded_docs).append(ids)
    d_tok = sum(len(x) for x in encoded_docs)
    v_tok = sum(len(x) for x in encoded_vert)
    rep_d = max(1, min(30, 6_000_000 // max(1, d_tok)))
    rep_v = max(1, min(10, 4_800_000 // max(1, v_tok)))
    print(f"文书 {len(encoded_docs)} 条 {d_tok/1e6:.2f}M ×{rep_d} · 竖式 {len(encoded_vert)} 条 {v_tok/1e6:.2f}M ×{rep_v}")

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "instr_seed3-000.bin"
    total = 0
    with out.open("wb") as fo:
        for ids_list, rep in ((encoded_docs, rep_d), (encoded_vert, rep_v)):
            for _ in range(rep):
                for ids in ids_list:
                    fo.write(np.asarray(ids, dtype=np.uint16).tobytes())
                    total += len(ids)
    (OUT / "state.json").write_text(json.dumps({
        "tokens": total, "shards": [out.name],
        "docs": {"rows": len(encoded_docs), "repeat": rep_d},
        "vertical": {"rows": len(encoded_vert), "repeat": rep_v},
        "source": "v8_5b doc_write + arm_B200k_ms5 文书类 + scratch_vertical 竖式",
        "note": "公文/信件/致辞 + 竖式算术 专用块（退火期补文体与算术过程）",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写出 {out} · {total/1e6:.2f}M token · {out.stat().st_size/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
