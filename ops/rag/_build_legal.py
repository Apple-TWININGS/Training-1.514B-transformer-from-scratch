"""建「法规 RAG 索引」：把 473MB 地方法规切成条款级块，向量化 + BM25 双索引。

为什么按「第X条」切
------------------
法规的天然边界是条款。按固定字数切会把「第十条」和它的内容切开，检索回来是断章。
所以先用 `第[一二三四五六七八九十百零〇]+条` 切条款，再对超长条款按 600 字细切。

范围
----
默认只索引与 OSS 线相关的子集（工程/合同/安全/环保/劳动/税收/海关/土地/质量），
共 3,995 个文件（实测产出 182,056 块）；`--all` 索引全部 30,881 个文件（473MB，CPU 上要几小时）。

产物
----
ops/rag/_data_legal/{chunks.json, emb.npy 或 emb_tfidf.pkl, mode.txt}
"""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import re
import time

import numpy as np

SRC = pathlib.Path(r"E:\BaiduNetdiskDownload\_SFT_20261027\国家法律法规_md")
WORK = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\rag\_data_legal")
WORK.mkdir(parents=True, exist_ok=True)
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"

KEYWORDS = r"工程建设|招标|投标|合同|安全|环保|环境|劳动|用工|税收|海关|进出口|土地|消防|特种设备|质量|冶金|金属|工业|能源|电力"
ARTICLE = re.compile(r"(第[一二三四五六七八九十百零〇0-9]{1,6}条)")
CHUNK = 600
OVERLAP = 80


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def split_articles(text: str) -> list[str]:
    """按「第X条」切；无条款的（决定/通知）整篇当一块。"""
    parts = ARTICLE.split(text)
    if len(parts) < 3:
        #: 没有条款标记 → 按长度切
        out, i = [], 0
        while i < len(text):
            piece = text[i:i + CHUNK].strip()
            if len(piece) >= 80:
                out.append(piece)
            i += CHUNK - OVERLAP
        return out
    out = []
    #: parts = [前文, 条标, 正文, 条标, 正文, ...]
    for i in range(1, len(parts), 2):
        art = parts[i]
        body = parts[i + 1] if i + 1 < len(parts) else ""
        sec = (art + body).strip()
        if len(sec) <= CHUNK:
            if len(sec) >= 40:
                out.append(sec)
        else:
            j = 0
            while j < len(sec):
                piece = sec[j:j + CHUNK].strip()
                if len(piece) >= 80:
                    out.append(piece)
                j += CHUNK - OVERLAP
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()

    files = sorted(SRC.rglob("*.md"))
    if not a.all:
        files = [f for f in files if re.search(KEYWORDS, f.name)]
    if a.max_files:
        files = files[:a.max_files]
    say(f"文件 {len(files):,} 个")

    chunks = []
    for i, p in enumerate(files, 1):
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue
        title = p.stem
        for piece in split_articles(txt):
            chunks.append({"text": piece, "heading": title[:70],
                           "source": str(p), "len": len(piece)})
        if i % 500 == 0:
            say(f"  {i}/{len(files)} · 块 {len(chunks):,}")
    say(f"切出 {len(chunks):,} 块（平均 {sum(c['len'] for c in chunks)/max(1,len(chunks)):.0f} 字）")

    texts = [(c["heading"] + " " + c["text"]) for c in chunks]
    #: 先把块落盘 —— 上一版向量化跑两小时被杀，块和向量一起丢，白干。
    (WORK / "chunks.json").write_text(json.dumps({"chunks": chunks}, ensure_ascii=False),
                                     encoding="utf-8")
    t0 = time.time()
    try:
        emb, mode = encode_resumable(texts), "bge"
    except Exception as e:  # noqa: BLE001
        say(f"嵌入不可用（{type(e).__name__}: {e}）→ TF-IDF")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                              max_features=200000, sublinear_tf=True, dtype=np.float32)
        emb = normalize(vec.fit_transform(texts))
        (WORK / "tfidf.pkl").write_bytes(pickle.dumps(vec))
        (WORK / "emb_tfidf.pkl").write_bytes(pickle.dumps(emb))
        mode = "tfidf"

    (WORK / "mode.txt").write_text(mode, encoding="utf-8")
    say(f"完成 · mode={mode} · 形状 {getattr(emb, 'shape', None)} · {time.time()-t0:.0f}s")


def encode_resumable(texts: list[str], batch: int = 64, every: int = 4000):
    """分片编码 + memmap 存盘 + 断点续跑。

    为什么值得这么麻烦
    ------------------
    182,056 块 × bge-small 在 16 核 CPU 上约 1.5-3 小时，中途被 360/关机/超时
    掐掉是常态。`m.encode(全部)` 是一次性调用，被杀就全丢（实测丢过一次，
    `_data_legal` 目录空空如也）。改成每 4,000 块把进度写进 memmap 与 json，
    重跑时从断点继续。
    """
    from sentence_transformers import SentenceTransformer

    n = len(texts)
    emb_path = WORK / "emb.npy"
    prog_path = WORK / "encode_progress.json"
    done = 0
    if prog_path.exists() and emb_path.exists():
        st = json.loads(prog_path.read_text(encoding="utf-8"))
        if st.get("n") == n:
            done = int(st.get("done", 0))
            say(f"续跑：已完成 {done:,}/{n:,}")
        else:
            say("块数变了 → 从头编码")
            emb_path.unlink()
            prog_path.unlink()
            done = 0

    say(f"载入 {EMBED_MODEL}…")
    m = SentenceTransformer(EMBED_MODEL, device="cpu")
    dim = m.get_sentence_embedding_dimension()
    if emb_path.exists():
        arr = np.lib.format.open_memmap(emb_path, mode="r+")
    else:
        arr = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float32,
                                        shape=(n, dim))
    say(f"形状 {n:,}×{dim} · memmap {emb_path.name} "
        f"({n * dim * 4 / 1e6:.0f}MB)")

    t0 = time.time()
    i = done
    while i < n:
        j = min(i + every, n)
        vec = m.encode(texts[i:j], batch_size=batch, show_progress_bar=False,
                       normalize_embeddings=True, convert_to_numpy=True)
        arr[i:j] = vec
        arr.flush()
        i = j
        prog_path.write_text(json.dumps({"n": n, "done": i, "dim": dim}), encoding="utf-8")
        sp = (i - done) / max(1e-9, time.time() - t0)
        eta = (n - i) / max(1e-9, sp) / 60
        say(f"  {i:,}/{n:,} ({i / n:.1%}) · {sp:.0f} 块/s · 剩 {eta:.0f} 分钟")
    return np.asarray(arr)


if __name__ == "__main__":
    main()
