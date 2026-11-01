"""RAG 检索端 + 40 题评测集（一个脚本三个子命令）。

为什么先做检索端
----------------
1B 还没开训，但 RAG 的 90% 是工程。检索质量决定「看资料答题」的天花板：
top-2 里没有答案，模型再怎么训也答不对。所以先把这个数字量出来。

子命令
------
    build     切块 + 向量化 + 建索引
    evalset   自动生成 40 题（30 可答 + 10 不可答，答案能回溯到原文）
    eval      混合检索（向量 + BM25）→ recall@2 / recall@5 / MRR

两种向量后端
------------
· bge：`BAAI/bge-small-zh-v1.5`，语义检索，需要能连 HF
· tfidf：字符 2-4gram（本机连不上 HF 时的降级路径），**必须保持 scipy 稀疏**，
  4 万块 × 20 万特征做 toarray() 会直接炸内存
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import re
import sys
import time
from collections import Counter

import numpy as np

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
WORK = REPO / "ops" / "rag" / "_data"
WORK.mkdir(parents=True, exist_ok=True)
EVID = REPO / "docs" / "evidence-20261029"

SOURCES = [
    pathlib.Path(r"D:\Users\wangx37\Desktop\JL\xuetangx\docs"),
    pathlib.Path(r"E:\BaiduNetdiskDownload\_要转MD\MD"),
    pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_txt_ocr"),
]
CHUNK = 320
OVERLAP = 60
MIN_PIECE = 80
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def iter_docs():
    for root in SOURCES:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in (".md", ".txt") or not p.is_file():
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                continue
            if len(txt) >= 200:
                yield p, txt


def chunk_doc(path: pathlib.Path, txt: str):
    """按 markdown 标题切段再细切；每块带 heading 面包屑。"""
    breadcrumb: list[str] = []
    buf: list[str] = []
    out = []

    def flush():
        if not buf:
            return
        body = re.sub(r"\s+", " ", " ".join(buf)).strip()
        buf.clear()
        if len(body) < MIN_PIECE:
            return
        start = 0
        while start < len(body):
            piece = body[start:start + CHUNK].strip()
            if len(piece) >= 40:
                out.append({"text": piece,
                            "heading": " > ".join(breadcrumb),
                            "source": str(path)})
            start += CHUNK - OVERLAP

    for ln in txt.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", ln.strip())
        if m:
            flush()
            lvl = len(m.group(1))
            breadcrumb[:] = breadcrumb[:lvl - 1] + [m.group(2).strip()]
        elif not ln.strip():
            flush()
        else:
            buf.append(ln)
    flush()
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in docs]
        self.dl = np.array([len(t) for t in docs], dtype=np.float32)
        self.N = len(docs)
        self.avgdl = float(self.dl.mean()) if self.N else 1.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.df = df

    def scores(self, qtoks: list[str]) -> np.ndarray:
        s = np.zeros(self.N, dtype=np.float32)
        for t in qtoks:
            f = self.df.get(t)
            if not f:
                continue
            idf = math.log(1 + (self.N - f + 0.5) / (f + 0.5))
            for i, c in enumerate(self.tf):
                tf = c.get(t, 0)
                if tf:
                    s[i] += idf * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return s


def tok(s: str) -> list[str]:
    import jieba
    return [w for w in (x.strip().lower() for x in jieba.lcut(s))
            if w and (len(w) > 1 or re.match(r"[\u4e00-\u9fff]", w))]


def cmd_build(args):
    chunks, ndocs = [], 0
    for p, txt in iter_docs():
        ndocs += 1
        chunks.extend(chunk_doc(p, txt))
    say(f"{ndocs} 个文档 → {len(chunks)} 块（块长 {CHUNK}）")

    texts = [(c["heading"] + " " + c["text"]) if c["heading"] else c["text"] for c in chunks]
    t0 = time.time()
    mode, emb = "tfidf", None
    try:
        from sentence_transformers import SentenceTransformer
        say(f"尝试载入 {EMBED_MODEL}…")
        m = SentenceTransformer(EMBED_MODEL, device="cpu")
        emb = m.encode(texts, batch_size=32, show_progress_bar=False,
                       normalize_embeddings=True, convert_to_numpy=True)
        mode = "bge"
    except Exception as e:  # noqa: BLE001
        say(f"嵌入模型不可用（{type(e).__name__}）→ 降级 TF-IDF 字符 2-4gram")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                              max_features=150000, sublinear_tf=True, dtype=np.float32)
        emb = normalize(vec.fit_transform(texts))
        (WORK / "tfidf.pkl").write_bytes(pickle.dumps(vec))

    if mode == "bge":
        np.save(WORK / "emb.npy", emb)
    else:
        (WORK / "emb_tfidf.pkl").write_bytes(pickle.dumps(emb))
    (WORK / "mode.txt").write_text(mode, encoding="utf-8")

    toks = [tok(c["text"]) for c in chunks]
    (WORK / "chunks.json").write_text(
        json.dumps({"chunks": chunks, "tokens": toks}, ensure_ascii=False), encoding="utf-8")
    say(f"完成 · mode={mode} · 形状={getattr(emb, 'shape', None)} · {time.time()-t0:.0f}s")


def cmd_evalset(args):
    d = json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))
    cand = [c for c in d["chunks"] if c["heading"] and len(c["text"]) > 120]
    say(f"候选块 {len(cand)} 个")
    rng = np.random.default_rng(20261029)
    items = []
    for j in rng.permutation(len(cand)):
        c = cand[j]
        head = c["heading"].split(" > ")[-1].strip()
        if len(head) < 4:
            continue
        sents = [s for s in re.split(r"[。；!?！？]", c["text"]) if 20 <= len(s) <= 160]
        if not sents:
            continue
        gold = sents[0].strip() + "。"
        if gold not in c["text"]:
            continue
        items.append({"q": f"根据资料，{head} 是什么？", "gold": gold, "answerable": True,
                      "chunk_source": c["source"], "chunk_heading": c["heading"]})
        if len(items) >= 30:
            break

    for q in ["2026 年诺贝尔物理学奖授予了谁？", "北京地铁 19 号线一共有多少座车站？",
              "《山海经》里记载了多少座山？", "国际空间站当前在轨的宇航员有几位？",
              "比亚迪 2025 年第三季度的营收是多少？", "《永乐大典》现存多少册？",
              "土星环的厚度大约是多少公里？", "中国人民银行 2026 年 10 月的 LPR 是多少？",
              "利物浦足球俱乐部上一场主场比赛的比分是多少？", "人类基因组里有多少个编码基因？"]:
        items.append({"q": q, "gold": None, "answerable": False,
                      "chunk_source": None, "chunk_heading": None})

    (WORK / "evalset40.json").write_text(json.dumps(items, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    say(f"写出 evalset40.json · 可答 {sum(1 for x in items if x['answerable'])} · "
        f"不可答 {sum(1 for x in items if not x['answerable'])}")


def cmd_eval(args):
    d = json.loads((WORK / "chunks.json").read_text(encoding="utf-8"))
    chunks, toks = d["chunks"], d["tokens"]
    mode = (WORK / "mode.txt").read_text(encoding="utf-8").strip()
    if mode == "bge":
        emb = np.load(WORK / "emb.npy")
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(EMBED_MODEL, device="cpu")
        vec = None
    else:
        emb = pickle.loads((WORK / "emb_tfidf.pkl").read_bytes())
        vec = pickle.loads((WORK / "tfidf.pkl").read_bytes())
        m = None
    bm = BM25(toks)
    items = json.loads((WORK / "evalset40.json").read_text(encoding="utf-8"))

    def search(q: str, k: int = 5):
        if mode == "bge":
            qe = m.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
            vs = emb @ qe
        else:
            vs = np.asarray(emb @ vec.transform([q]).T.todense()).ravel()
        bs = bm.scores(tok(q))

        def nz(x):
            lo, hi = float(x.min()), float(x.max())
            return (x - lo) / (hi - lo) if hi > lo else x * 0

        hyb = 0.6 * nz(vs) + 0.4 * nz(bs)
        return np.argsort(-hyb)[:k]

    n_ans = hits2 = hits5 = 0
    mrr = 0.0
    detail = []
    for it in items:
        if not it["answerable"]:
            continue
        n_ans += 1
        gold = re.sub(r"\s+", "", it["gold"])[:60]
        rank = None
        top = search(it["q"], 5)
        for r, ci in enumerate(top, 1):
            if gold in re.sub(r"\s+", "", chunks[int(ci)]["text"]):
                rank = r
                break
        detail.append({"q": it["q"], "rank": rank,
                       "top1_heading": chunks[int(top[0])]["heading"][:40]})
        if rank:
            hits5 += 1
            mrr += 1.0 / rank
            if rank <= 2:
                hits2 += 1

    r2 = hits2 / max(1, n_ans) * 100
    r5 = hits5 / max(1, n_ans) * 100
    say(f"后端 {mode} · 块 {len(chunks)} · 可答题 {n_ans}")
    say(f"recall@2 = {r2:.1f}% · recall@5 = {r5:.1f}% · MRR = {mrr/max(1,n_ans):.3f}")
    miss = [x for x in detail if x["rank"] is None]
    say(f"完全未命中 {len(miss)} 道（这类题对任何生成模型都是无解的）")
    for x in miss[:6]:
        say(f"   {x['q'][:44]} → top1《{x['top1_heading']}》")

    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "rag_retrieval.json").write_text(json.dumps({
        "backend": mode, "chunks": len(chunks), "n_answerable": n_ans,
        "recall@2": round(r2, 1), "recall@5": round(r5, 1),
        "mrr": round(mrr / max(1, n_ans), 3), "miss": len(miss),
        "note": "bge 语义后端未跑通（本机无法访问 HF），这是 TF-IDF + BM25 的词法基线",
        "detail": detail}, ensure_ascii=False, indent=1), encoding="utf-8")
    say("写出 docs/evidence-20261029/rag_retrieval.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "evalset", "eval"])
    a = ap.parse_args()
    {"build": cmd_build, "evalset": cmd_evalset, "eval": cmd_eval}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
