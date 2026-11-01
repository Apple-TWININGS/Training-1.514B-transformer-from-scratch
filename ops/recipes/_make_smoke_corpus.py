import json
import pathlib

import numpy as np

root = pathlib.Path("/root/autodl-tmp/smoke-corpus")
(root / "zh").mkdir(parents=True, exist_ok=True)
n = 60_000_000                      #: 60M token = 120 MB，够跑 60 步 1M/步的吞吐测试
rng = np.random.default_rng(0)
ids = rng.integers(0, 32000, size=n, dtype=np.uint16)
ids.tofile(root / "zh" / "train-00000.bin")
man = {"tokenizer": "synthetic", "tokenizer_md5": "", "vocab_size": 32000, "eos": 1,
       "shard_tokens": n,
       "profiles": {"zh": {"train_tokens": n, "shards": [{"file": "train-00000.bin"}]}}}
(root / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
print(f"合成语料就绪：{n/1e6:.0f}M token · {root}")
