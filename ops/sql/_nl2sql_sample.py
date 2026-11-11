# -*- coding: utf-8 -*-
"""NL→SQL 抽样：用 1.5B + 标识符约束解码，生成 SQL（在 002 上跑，CPU）。

提示格式（base 模型没有指令微调，所以用最简单直白的续写格式）：

    【表结构】
    documents(id, title, ...)
    ...
    【问题】<问题>
    【SQL】SELECT ...

每一步对词表算 mask：当前正在写标识符时，只允许能构成 schema 名字前缀的 token。
结果写成 JSONL，回本地再用 hub.db 做 post_check。
"""
import json
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from ops.chat.spec_decode import build_draft, load_ckpt      # noqa: E402
from ops.sql.name_mask import SchemaNames, current_word, in_identifier_position  # noqa: E402
from ops.tok.unified import get                               # noqa: E402

CKPT = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"
SCHEMA = "/root/_hub_schema/schema.json"
QS = "/root/_hub_schema/questions.jsonl"
OUT = "/root/_hub_nl2sql.jsonl"
MAX_NEW = 40
N_Q = 20


def build_prompt(schema, question):
    lines = []
    for t, cols in schema["tables"].items():
        lines.append(f"{t}({', '.join(cols[:10])})")
    return ("【表结构】\n" + "\n".join(lines) +
            "\n【问题】" + question + "\n【SQL】SELECT ")


def main():
    u = get()
    schema = json.load(open(SCHEMA, encoding="utf-8"))
    names = SchemaNames(schema["tables"])
    qs = [json.loads(l) for l in open(QS, encoding="utf-8") if l.strip()][:N_Q]

    arch, vocab, sd, step = load_ckpt(CKPT)
    target = build_draft(arch, vocab, sd, arch["n_layer"])[0]
    torch.set_num_threads(16)
    print(f"模型 step {step:,} · {len(qs)} 个问题 · max_new {MAX_NEW}", flush=True)

    #: 预解析每个 token 的字符串（65k 词表，只做一次）
    t0 = time.time()
    pieces = []
    for i in range(u.vocab):
        try:
            pieces.append(u.tok.decode([i]))
        except Exception:
            pieces.append("")
    print(f"词表解码 {time.time()-t0:.1f}s", flush=True)

    rows = []
    for qi, item in enumerate(qs, 1):
        prompt = build_prompt(schema, item["q"])
        ids = u.encode(prompt)
        st = "SELECT "
        cur = torch.tensor([ids], device="cpu")
        logits, past = target(cur, None, True)
        out_ids = []
        t0 = time.time()
        for _ in range(MAX_NEW):
            lg = logits[0, -1]
            #: 标识符位置 → 只允许「当前词 + token」仍是某个 schema 名字前缀
            if in_identifier_position(st):
                w = current_word(st)
                allowed = torch.zeros_like(lg, dtype=torch.bool)
                for tid in range(u.vocab):
                    p = pieces[tid]
                    if not p:
                        continue
                    joined = (w + p).strip()
                    if not joined or not all(c.isalnum() or c == "_" for c in joined):
                        allowed[tid] = True          # 分隔符/引号一律放行
                        continue
                    if any(n.startswith(joined) for n in names.allnames):
                        allowed[tid] = True
                if allowed.any():
                    lg = lg.masked_fill(~allowed, float("-inf"))
            tid = int(torch.argmax(lg).item())
            piece = pieces[tid]
            out_ids.append(tid)
            st += piece
            if piece.strip() == ";" or st.count(";") >= 1:
                break
            logits, past = target(torch.tensor([[tid]], device="cpu"), past, True)
        sql = u.decode(out_ids)
        rows.append({"q": item["q"], "table": item["table"], "sql_hint": item["sql_hint"],
                     "sql": sql, "secs": round(time.time() - t0, 1)})
        print(f"[{qi}/{len(qs)}] {item['q'][:24]} → {sql[:70]}", flush=True)

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
