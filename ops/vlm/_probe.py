# -*- coding: utf-8 -*-
"""探测公开图文数据集在 hf-mirror 上是否可拉、字段名是什么（只读少量样本）。

用法（051 上跑）：
    HF_ENDPOINT=https://hf-mirror.com python ops/vlm/_probe.py
"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

CANDIDATES = [
    ("FreedomIntelligence/ALLaVA-4V", None),
    ("liuhaotian/LLaVA-Pretrain", None),
    ("HuggingFaceM4/TextCaps", None),
    ("HuggingFaceM4/WebSight", None),
    ("lmms-lab/COCO-CN", None),
    ("BAAI/COCO-CN", None),
]


def probe(name, config):
    from datasets import load_dataset
    try:
        ds = load_dataset(name, config, split="train", streaming=True)
        it = iter(ds)
        first = next(it)
        cols = list(first.keys())
        print(f"✓ {name}")
        print(f"    字段: {cols}")
        for c in cols:
            v = first[c]
            t = type(v).__name__
            if isinstance(v, str):
                print(f"      {c}: str  len={len(v)} 样例={v[:60]!r}")
            else:
                print(f"      {c}: {t}")
        return True
    except Exception as e:                       # noqa: BLE001
        print(f"✗ {name}: {type(e).__name__}: {str(e)[:160]}")
        return False


if __name__ == "__main__":
    ok = 0
    for name, cfg in CANDIDATES:
        ok += 1 if probe(name, cfg) else 0
    print(f"\n可用 {ok}/{len(CANDIDATES)}")
