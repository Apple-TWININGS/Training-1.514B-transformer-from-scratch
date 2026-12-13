# -*- coding: utf-8 -*-
"""RAG 问答：直接读 index.json / kb_index.json（BM25），检索后拼接 prompt 生成。

用法：
  python ops/gen/rag_answer.py --ckpt ... --questions q.jsonl --out a.jsonl \
      --index /root/rag/index.json --topk 5 [--both /root/rag/kb_index.json]
"""
from __future__ import annotations
import argparse, json, math, pathlib, sys

import jieba

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


class BM25:
    def __init__(self, idx: dict):
        self.chunks = idx["chunks"]
        self.n = int(idx["n"])
        self.avgdl = float(idx["avgdl"])
        self.df = idx["df"]
        self.k1, self.b = 1.5, 0.75

    def idf(self, t: str) -> float:
        df = self.df.get(t, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query: str, topk: int = 5):
        qterms = [t for t in jieba.lcut_for_search(query) if t.strip()]
        seen, terms = set(), []
        for t in qterms:
            if t not in seen:
                seen.add(t); terms.append(t)
        scores = []
        for i, c in enumerate(self.chunks):
            toks = c.get("tokens") or []
            if not toks:
                continue
            dl = len(toks)
            tf = {}
            for t in toks:
                if t in seen:
                    tf[t] = tf.get(t, 0) + 1
            if not tf:
                continue
            s = 0.0
            for t, f in tf.items():
                s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                scores.append((s, i, c))
        scores.sort(key=lambda x: -x[0])
        return scores[:topk]


def build_prompt(q: str, hits) -> str:
    parts = ["请依据以下资料回答问题；若资料不足以回答，请明确说“资料未覆盖”，不要编造。",
             "回答格式：先给结论，再分点说明，最后标注引用资料编号。", ""]
    for i, (s, _, c) in enumerate(hits, 1):
        doc = c.get("doc", "")
        art = c.get("article", "")
        kind = c.get("kind", "")
        parts.append(f"【资料{i}】{doc} {art}（{kind}）\n{c.get('text','')[:600]}")
    parts.append(f"\n问题：{q}\n答：")
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--questions", required=True, help="jsonl: {\"q\": ...}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default="/root/rag/index.json")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=300)
    a = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location("ev610", str(REPO / "ops/eval/_eval610.py"))
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(ev.TOK)

    idx = json.loads(pathlib.Path(a.index).read_text(encoding="utf-8"))
    bm = BM25(idx)
    model = ev.build(a.ckpt); model.eval()
    qs = [json.loads(l) for l in pathlib.Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = pathlib.Path(a.out).open("w", encoding="utf-8")
    for rec in qs:
        q = rec["q"]
        hits = bm.search(q, a.topk)
        prompt = build_prompt(q, hits)
        ans = ev.gen(model, tok, prompt, max_new=a.max_new)
        row = {"q": q, "answer": ans.strip(),
               "cites": [{"doc": c.get("doc"), "article": c.get("article"), "kind": c.get("kind"),
                          "score": round(s, 2), "text": c.get("text", "")[:300]} for s, _, c in hits]}
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Q: {q[:40]} -> {len(ans)} chars, top1={hits[0][2].get('doc','')[:20] if hits else '-'}", flush=True)
    out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
