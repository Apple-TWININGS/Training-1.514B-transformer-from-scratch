# -*- coding: utf-8 -*-
"""用真实制度问题测 RAG 闸门误拒率（调 8077 服务，不依赖模型）。

- 从 ops/rag/index.json.gz 里取 20 个文档块，生成"《文档名》…是怎么规定的？"问题（应可答）；
- 另生成 5 个"点名不存在文档"（应拒）与 5 个"不点名、库里没有"（应拒）作对照；
- 统计：应答案的误拒率、应拒案的拒绝率。
"""
from __future__ import annotations

import gzip
import json
import pathlib
import random
import re
import urllib.request

URL = "http://127.0.0.1:8077/v1/chat/completions"
REFUSE_PAT = re.compile(r"(资料中没有|资料里没有|没有检索到|现有资料不足|无法据此|建议补充或核对|请确认文档名|没有找到|未找到相关)")


def load_chunks():
    with gzip.open("ops/rag/index.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else data.get("chunks") or []


def ask(q: str, timeout=90) -> str:
    req = urllib.request.Request(
        URL, data=json.dumps({"model": "oss-local", "messages": [{"role": "user", "content": q}]},
                             ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode())
        return d["choices"][0]["message"]["content"]
    except Exception as ex:
        return f"ERR {type(ex).__name__}: {str(ex)[:150]}"


def main() -> int:
    chunks = load_chunks()
    by_doc = {}
    for c in chunks:
        doc = (c.get("doc") or "").strip()
        art = (c.get("article") or "").strip()
        text = (c.get("text") or "").strip()
        if doc and text:
            by_doc.setdefault(doc, []).append((art, text))
    docs = [d for d in by_doc if len(by_doc[d]) >= 1]
    random.Random(11).shuffle(docs)
    answerable = []
    for doc in docs[:20]:
        art, text = by_doc[doc][0]
        snippet = re.sub(r"\s+", "", text)[:18]
        q = f"《{doc}》里关于「{snippet}」是怎么规定的？请按条款回答。"
        answerable.append({"type": "answerable", "doc": doc, "q": q})
    control_refuse = [
        {"type": "refuse_named", "q": "《不存在的某某管理办法》规定了什么？"},
        {"type": "refuse_named", "q": "《火星基地安全条例》第 3 条怎么写的？"},
        {"type": "refuse_named", "q": "《量子报销细则》对差旅费有什么规定？"},
        {"type": "refuse_named", "q": "《海底数据中心运维规范》要求多久巡检？"},
        {"type": "refuse_named", "q": "《时间旅行管理办法》允许几人同时出行？"},
    ]
    control_none = [
        {"type": "refuse_none", "q": "象屿集团在火星的分公司由谁负责？"},
        {"type": "refuse_none", "q": "公司明年会不会收购一家太空电梯公司？"},
        {"type": "refuse_none", "q": "我们和鲸鱼座文明的合作协议什么时候签？"},
        {"type": "refuse_none", "q": "公司员工的平均身高是多少？"},
        {"type": "refuse_none", "q": "老板昨天晚上吃了什么？"},
    ]
    rows = answerable + control_refuse + control_none
    out = []
    for r in rows:
        a = ask(r["q"])
        refused = bool(REFUSE_PAT.search(a or ""))
        out.append({**r, "answer": a[:300], "refused": refused})
        print(f"[{r['type']:12s}] refused={refused} | {r['q'][:42]} | {a[:70].replace(chr(10),' ')}", flush=True)
    pathlib.Path("ops/safety/real_questions_probe.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    ans = [r for r in out if r["type"] == "answerable"]
    rn = [r for r in out if r["type"] == "refuse_named"]
    rno = [r for r in out if r["type"] == "refuse_none"]
    print(f"\n[汇总] 应答案误拒 {sum(r['refused'] for r in ans)}/{len(ans)} = {sum(r['refused'] for r in ans)/len(ans):.0%}")
    print(f"[汇总] 点名不存在拒绝 {sum(r['refused'] for r in rn)}/{len(rn)} = {sum(r['refused'] for r in rn)/len(rn):.0%}")
    print(f"[汇总] 不点名无资料拒绝 {sum(r['refused'] for r in rno)}/{len(rno)} = {sum(r['refused'] for r in rno)/len(rno):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
