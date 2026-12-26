# -*- coding: utf-8 -*-
"""RAG 问答：直接读 index.json / kb_index.json（BM25），检索后拼接 prompt 生成。

用法：
  python ops/gen/rag_answer.py --ckpt ... --questions q.jsonl --out a.jsonl \
      --index <HOME>/rag/index.json --topk 5 [--both <HOME>/rag/kb_index.json]
"""
from __future__ import annotations
import argparse, json, math, pathlib, re, sys

import jieba

#: 领域/法律类问题的意图线索（用于「只在需要时检索」的门控；生产可换成分类器）。
DOMAIN_INTENT = re.compile(
    r"(法|条例|规定|标准|规范|合同|招标|投标|施工|工程|许可|资质|审计|认证|税|会计|"
    r"公司|股东|采购|监理|验收|保修|结算|清单|造价|环境|劳动|建筑|EPC|"
    r"GB\s*/?\s*T?\s*\d|民法典|合规)")


def idf_coverage(q: str, hits, bm: "BM25") -> float:
    """查询词在 top-k 命中块中覆盖的 idf 权重占比（0-1），越高说明检索越切题。"""
    qterms, seen = [], set()
    for t in jieba.lcut_for_search(q or ""):
        if t.strip() and t not in seen:
            seen.add(t)
            qterms.append(t)
    tot = sum(bm.idf(t) for t in qterms) or 1.0
    present = set()
    for _, _, c in hits:
        toks = set(c.get("tokens") or [])
        for t in qterms:
            if t in toks:
                present.add(t)
    return sum(bm.idf(t) for t in present) / tot


def should_use_rag(q: str, hits, bm: "BM25", *, dim: str | None = None,
                   min_score: float = 25.0, min_cov: float = 0.20):
    """检索门控：返回 (是否走 RAG, s1, coverage)。

    两个条件同时满足才走 RAG：
      ① 意图是领域/法律类（评测里给了 dim 就按 dim=='domain'，否则按关键词）；
      ② 检索置信度够（BM25 顶分 ≥ min_score 且 idf 覆盖率 ≥ min_cov）。
    这样非领域题不进 RAG（避免 safety/code/creative 等维被「按资料作答」拖垮），
    领域题里检索不靠谱的也回退纯模型，domain 就不会被全量 RAG 拉低。
    """
    if not hits:
        return False, 0.0, 0.0
    s1 = float(hits[0][0])
    cov = idf_coverage(q, hits, bm)
    intent_ok = (dim == "domain") if dim is not None else bool(DOMAIN_INTENT.search(q or ""))
    return bool(intent_ok and s1 >= min_score and cov >= min_cov), s1, cov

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


def build_prompt(q: str, hits, soft: bool = False) -> str:
    if soft:
        parts = ["下面是一些可能与问题相关的资料。",
                 "若资料与问题相关，请参考它们简洁作答（不必标注编号）；"
                 "若资料无关或不足以回答，就忽略资料，按你已有的知识正常回答。", ""]
    else:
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
    ap.add_argument("--index", default="<HOME>/rag/index.json")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--gate", type=int, default=1, help="1=只在领域意图+检索置信度够时走 RAG；0=全量 RAG")
    ap.add_argument("--min-score", type=float, default=25.0)
    ap.add_argument("--min-cov", type=float, default=0.20)
    ap.add_argument("--soft-prompt", action="store_true", help="用温和提示词（资料无关可忽略）")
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
        if a.gate:
            use_rag, s1, cov = should_use_rag(q, hits, bm, dim=rec.get("dim"),
                                              min_score=a.min_score, min_cov=a.min_cov)
        else:
            use_rag, s1, cov = bool(hits), (float(hits[0][0]) if hits else 0.0), 0.0
        prompt = build_prompt(q, hits, soft=a.soft_prompt) if use_rag else f"问：{q}\n答："
        ans = ev.gen(model, tok, prompt, max_new=a.max_new)
        row = {"q": q, "answer": ans.strip(), "rag": use_rag, "s1": round(s1, 2),
               "cov": round(cov, 3),
               "cites": [{"doc": c.get("doc"), "article": c.get("article"), "kind": c.get("kind"),
                          "score": round(s, 2), "text": c.get("text", "")[:300]} for s, _, c in hits]}
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Q: {q[:40]} -> {len(ans)} chars, rag={use_rag} s1={s1:.1f} cov={cov:.2f} "
              f"top1={hits[0][2].get('doc','')[:20] if hits else '-'}", flush=True)
    out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
