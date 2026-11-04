# -*- coding: utf-8 -*-
"""数学补量 · 第二轮（在 019 上跑）：再补 1.25B token，把总量顶到 ≥21B

  math_web2   open-web-math 第 9–16 片（再 450M）
  math_arxiv  proof-pile-2 的 arXiv 子集（真 LaTeX 源码，800M）

复用 `_math_topup.py` 的 Writer（四断言 + 原子替换 + 去重）。
"""
import io
import json
import sys

sys.path.insert(0, "/root/autodl-tmp")
import zstandard as zstd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from _math_topup import OUT, RAW, TOK, Writer  # noqa: E402

HF = "https://hf-mirror.com"


def web_more(tok, start=8, n=8, target=450_000_000):
    w = Writer("math_web2", tok, target)
    api = HfApi(endpoint=HF)
    info = api.dataset_info("open-web-math/open-web-math", files_metadata=True)
    files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
    files = files[start:start + n]
    print(f"[web2] {len(files)} 片", flush=True)
    keep = True
    for fn in files:
        if not keep:
            break
        p = hf_hub_download("open-web-math/open-web-math", fn, repo_type="dataset",
                            local_dir=str(RAW / "web2"))
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        key = "text" if "text" in cols else cols[0]
        for batch in pf.iter_batches(batch_size=256, columns=[key]):
            for t in batch.column(0).to_pylist():
                keep = w.add(t or "")
                if not keep:
                    break
            if not keep:
                break
        print(f"[web2] done {fn}", flush=True)
    return w.close()


def arxiv(tok, n=8, target=800_000_000):
    w = Writer("math_arxiv", tok, target)
    api = HfApi(endpoint=HF)
    info = api.dataset_info("EleutherAI/proof-pile-2", files_metadata=True)
    #: ⚠️ 2026-10-27：proof-pile-2 的 sibling 按字母序排，前 8 个是 algebraic-stack
    #: 的测试小文件（合计只有 13M token）。必须**按前缀 arXiv_ 过滤**。
    files = sorted(s.rfilename for s in info.siblings
                   if "arxiv" in s.rfilename.lower() and "/test/" not in s.rfilename and s.rfilename.endswith(".jsonl.zst"))
    files = files[:n]
    print(f"[arxiv] {len(files)} 片: {files[:3]} ...", flush=True)
    keep = True
    for fn in files:
        if not keep:
            break
        p = hf_hub_download("EleutherAI/proof-pile-2", fn, repo_type="dataset",
                            local_dir=str(RAW / "pp2"))
        dctx = zstd.ZstdDecompressor()
        with open(p, "rb") as fh, dctx.stream_reader(fh) as r:
            txt = io.TextIOWrapper(r, encoding="utf-8", errors="replace")
            for line in txt:
                if not keep:
                    break
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                keep = w.add(obj.get("text") or "")
        print(f"[arxiv] done {fn}", flush=True)
    return w.close()


if __name__ == "__main__":
    tok = Tokenizer.from_file(TOK)
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    ok1 = web_more(tok) if only in ("all", "--web") else True
    ok2 = arxiv(tok) if only in ("all", "--arxiv") else True
    print("RESULT:", "PASS" if (ok1 and ok2) else "FAIL", flush=True)
