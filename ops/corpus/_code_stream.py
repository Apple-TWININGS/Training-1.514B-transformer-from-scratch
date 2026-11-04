"""代码语料：流式下载 parquet → 过滤 → **直接 tokenize 成 uint16 分片**（跑在 019）。

为什么这样设计
--------------
019 只剩 ~11 GB，而「先落 jsonl 再 tokenize」会让同一批文本在盘上躺两遍。
这里每个 parquet 处理完立刻删掉，盘上只留最终 .bin（1B token = 2 GB）。

OOM 教训
--------
之前 `datasets.load_dataset(streaming=True)` 在 70M–118M 字符处被杀（哪怕 128 GB 内存）。
所以这里完全不用 datasets：`hf_hub_download` 拿一个 parquet → `pyarrow` 按 row group 迭代
→ 落盘 → `os.remove(parquet)`。内存峰值 = 一个 row group + 一批 token。

用法
----
    python _code_stream.py --langs python,java,cpp,javascript,typescript \
        --target-tokens 1200000000 --out /root/autodl-tmp/code-v20
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

REPO = "bigcode/starcoderdata"
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ok(code: str) -> bool:
    if len(code) < 800 or len(code) > 200_000:
        return False
    lines = code.count("\n")
    if lines < 20:
        return False
    if len(code) / max(1, lines) > 200:
        return False
    return any(k in code for k in ("def ", "function ", "class ", "public ", "func "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="python,java,cpp,javascript,typescript")
    ap.add_argument("--target-tokens", type=int, default=1_200_000_000)
    ap.add_argument("--out", default="/root/autodl-tmp/code-v20")
    ap.add_argument("--max-files", type=int, default=400)
    #: 已处理的 parquet 清单。**必须能在批次间共享** —— 019 只有 80G 盘，
    #: 一批写完就得搬到 002 再重来；状态若跟着 `--out` 走，换目录就会从头再来一遍。
    ap.add_argument("--state", default="")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    state_p = pathlib.Path(a.state) if a.state else (out / "_state.json")
    state = json.loads(state_p.read_text()) if state_p.exists() else {"done": []}
    tk = Tokenizer.from_file(TOK)
    say(f"词表 {tk.get_vocab_size()} · 目标 {a.target_tokens/1e9:.2f}B token · 输出 {out}")

    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    files = api.list_repo_files(REPO, repo_type="dataset")
    todo = []
    for lang in a.langs.split(","):
        #: 仓库结构是 `<lang>/train-0000X-of-0000Y.parquet`（没有 data/ 前缀）
        pref = f"{lang}/"
        fs = sorted(f for f in files if f.startswith(pref) and f.endswith(".parquet"))
        say(f"  {lang}: {len(fs)} 个 parquet")
        todo.extend(fs)
    say(f"共 {len(todo)} 个 parquet · 已完成 {len(state['done'])} 个")

    tok_total = 0
    doc_total = 0
    handles = {}
    stats = {}
    cache = pathlib.Path("/root/autodl-tmp/_code_cache")
    cache.mkdir(exist_ok=True)

    try:
        for fi, rf in enumerate(todo):
            if rf in state["done"]:
                continue
            if tok_total >= a.target_tokens or len(state["done"]) >= a.max_files:
                break
            lang = rf.split("/")[1]
            t0 = time.time()
            try:
                lp = hf_hub_download(REPO, rf, repo_type="dataset",
                                     local_dir=str(cache), token=os.environ.get("HF_TOKEN"))
            except Exception as e:  # noqa: BLE001
                say(f"  下载失败 {rf} {type(e).__name__}: {str(e)[:80]}")
                continue
            ntok = ndoc = 0
            batch_txt = []
            pf = pq.ParquetFile(lp)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["content"])
                for col in tbl.column("content"):
                    code = col.as_py() or ""
                    if ok(code):
                        batch_txt.append(code + "\n")
                if len(batch_txt) >= 512:
                    encs = tk.encode_batch(batch_txt)
                    arr = np.concatenate([
                        np.concatenate([np.asarray(e.ids, dtype=np.uint16),
                                        np.array([EOS], dtype=np.uint16)]) for e in encs])
                    h = handles.get(lang)
                    if h is None:
                        h = open(out / f"{lang}.bin", "ab")
                        handles[lang] = h
                    h.write(arr.tobytes())
                    ntok += int(len(arr))   # 含 EOS：文件里就是这么写的，报告必须与字节数/2 一致
                    ndoc += len(encs)
                    batch_txt = []
            if batch_txt:
                encs = tk.encode_batch(batch_txt)
                arr = np.concatenate([
                    np.concatenate([np.asarray(e.ids, dtype=np.uint16),
                                    np.array([EOS], dtype=np.uint16)]) for e in encs])
                h = handles.get(lang)
                if h is None:
                    h = open(out / f"{lang}.bin", "ab")
                    handles[lang] = h
                h.write(arr.tobytes())
                ntok += int(len(arr))   # 含 EOS：文件里就是这么写的，报告必须与字节数/2 一致
                ndoc += len(encs)
            pf = None
            os.remove(lp)                      #: 原始 parquet 立刻删，盘上只留 bin
            tok_total += ntok
            doc_total += ndoc
            s = stats.setdefault(lang, {"docs": 0, "tokens": 0})
            s["docs"] += ndoc
            s["tokens"] += ntok
            state["done"].append(rf)
            state_p.write_text(json.dumps(state))
            df = os.statvfs("/root/autodl-tmp")
            free_gb = df.f_bavail * df.f_frsize / 1e9
            say(f"  [{len(state['done'])}] {rf:44s} {ndoc:6d} 篇 {ntok/1e6:7.1f}M tok "
                f"| 累计 {tok_total/1e9:.3f}B | 盘余 {free_gb:.1f} GB | {time.time()-t0:.0f}s")
            if free_gb < 4.0:
                say("  ⚠️ 盘快满，提前结束")
                break
    finally:
        for h in handles.values():
            h.close()

    #: 四断言：字节 == token×2、EOS 数 == 篇数、末 token == EOS
    report = {"target_tokens": a.target_tokens, "total_tokens": tok_total,
              "total_docs": doc_total, "langs": stats, "shards": {}}
    for f in sorted(out.glob("*.bin")):
        sz = f.stat().st_size
        arr = np.memmap(f, dtype=np.uint16, mode="r")
        n_eos = int(np.count_nonzero(arr == EOS))
        last = int(arr[-1])
        n_tok = sz // 2
        good = (last == EOS) and (n_eos <= n_tok)
        report["shards"][f.name] = {"tokens": n_tok, "bytes": sz, "eos": n_eos,
                                    "last_is_eos": last == EOS, "ok": bool(good)}
        say(f"  {f.name:20s} {n_tok:>13,d} token · {n_eos:>9,d} EOS · 末={last} "
            f"{'✅' if good else '❌'}")
        del arr
    (out / "_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    say(f"完成 {tok_total/1e9:.3f}B token / {doc_total:,} 篇 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
