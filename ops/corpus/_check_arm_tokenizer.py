"""读 250M 臂的 meta，看它要求哪个分词器产物，并与本机 corpus/ 下实有的比对。"""
from __future__ import annotations

import json
import pathlib

import torch

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
CANDS = [
    pathlib.Path(r"E:\模型权重备份\_sft250m"),
    REPO / "checkpoints" / "_sft250m",
    pathlib.Path(r"E:\backup\D-cleanup-2026-10-20\_sft250m"),
]

have = {d.parent.parent.parent.name + "/" + d.parent.parent.name + "/" + d.parent.name
        for d in REPO.glob("corpus/*/tokenized-*/*/tokenizer") if (d / "meta.json").is_file()}

for arm in ("r22L", "sft250m-r22L", "r19b", "sft250m-r19b"):
    path = None
    for base in CANDS:
        for ext in (".pt",):
            p = base / (arm + ext)
            if p.is_file():
                path = p
                break
        if path:
            break
    if not path:
        print(f"{arm}: 本机找不到权重")
        continue
    d = torch.load(path, map_location="cpu", weights_only=False)
    meta = d.get("meta") or {}
    print(f"\n=== {arm} ===")
    print("  tokenizer_name:", meta.get("tokenizer_name"))
    print("  vocab_pad     :", meta.get("vocab_pad"))
    print("  corpus        :", meta.get("corpus"))
    print("  corpus_version:", meta.get("corpus_version"))
    want = (f"{pathlib.Path(str(meta.get('corpus') or '')).name}/tokenized-{meta.get('corpus_version')}/"
            f"{meta.get('tokenizer_name')}-pad{meta.get('vocab_pad')}")
    print("  期望目录      :", want)
    print("  本机有?       :", want in have or any(want.split('/')[-1] in h for h in have))
    #: 列出名字接近的
    near = [h for h in have if str(meta.get("tokenizer_name") or "") in h]
    if near:
        print("  名字相近的    :", near[:4])
