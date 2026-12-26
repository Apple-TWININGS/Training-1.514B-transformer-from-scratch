#!/bin/bash
${HOME}/miniconda3/bin/python - <<'PY'
import os, re, json, glob
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

tk = open("${HOME}/.cache/huggingface/token").read().strip()
p = hf_hub_download("math-ai/AutoMathText-2.5", "math_web/0-10/part-00005-of-00100.parquet",
                    repo_type="dataset", token=tk, local_dir="${HOME}/amt/raw")
f = pq.ParquetFile(p)
t = f.read_row_group(0, columns=["text", "score", "tokens"]).to_pydict()
texts = [x for x in t["text"] if x]
sc = np.array([x for x in t["score"] if x is not None])
print(f"采样 {len(texts)} 行 · 文件 {os.path.getsize(p)/1e6:.0f} MB")

print("\n=== score 分布 ===")
for q in (1, 10, 25, 50, 75, 90, 99):
    print(f"  P{q:2d} = {np.percentile(sc, q):.4f}")
print(f"  max = {sc.max():.4f} · >=0.7 的占比 {(sc>=0.7).mean()*100:.2f}%")

L = np.array([len(x) for x in texts])
print("\n=== 长度分布（字符）===")
for q in (1, 25, 50, 75, 99):
    print(f"  P{q:2d} = {int(np.percentile(L, q)):,}")
print(f"  >=800 字占比 {(L>=800).mean()*100:.2f}%")

TEX = re.compile(r"\$[^$]{2,}|\\(frac|begin|sum|int|sqrt|alpha|beta|theta|lambda|mathbf|mathbb)")
n_tex = sum(1 for x in texts if TEX.search(x))
n_dollar = sum(1 for x in texts if "$" in x)
n_bs = sum(1 for x in texts if "\\" in x)
print(f"\n=== LaTeX 标记 ===")
print(f"  正则命中      {n_tex:,} / {len(texts):,} = {n_tex/len(texts)*100:.2f}%")
print(f"  含 $          {n_dollar:,} = {n_dollar/len(texts)*100:.2f}%")
print(f"  含反斜杠      {n_bs:,} = {n_bs/len(texts)*100:.2f}%")

print("\n=== 三个样例（前 200 字）===")
for x in texts[:3]:
    print("  ---")
    print("  " + x[:200].replace("\n", " "))

#: 阈值放宽后的留存率
for thr in (0.0, 0.3, 0.5, 0.7):
    for need_tex in (True, False):
        keep = 0
        for x, s in zip(texts, t["score"]):
            if s is not None and s < thr: continue
            if len(x) < 800: continue
            if need_tex and not TEX.search(x): continue
            keep += 1
        print(f"  thr={thr:.1f} need_tex={need_tex}: 留 {keep:,} = {keep/len(texts)*100:.2f}%")
PY
