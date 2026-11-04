"""查 v20 里到底有多少 Project Gutenberg 内容，以及是哪一类。

判据（内容层，不看 profile 名）
------------------------------
· Gutenberg 每本书都有投头尾模板：`*** START OF`、`*** END OF`、`Project Gutenberg`
· 经典英文名著的可识别片段：Pride and Prejudice / Moby Dick / Shakespeare / Dickens
· 还有哪些公有领域来源：`public domain`、`archive.org`

采样 4M token/候选 profile。
"""
import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

MAN = pathlib.Path("/root/autodl-tmp/corpus-v20/manifest.json")
TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
P = json.loads(MAN.read_text())["profiles"]

KEYS = ["Project Gutenberg", "*** START OF", "*** END OF", "gutenberg",
        "Pride and Prejudice", "Moby Dick", "Shakespeare", "Dickens",
        "CHAPTER I", "Chapter I", "public domain", "archive.org",
        "ISBN", "Table of Contents"]
TARGETS = ["public_domain", "en_dedup", "md_book", "en_plus3", "ic2_lit", "novel"]
N = 4_000_000


def main():
    print(f"{'profile':16s}{'tokens':>10s}  " + " ".join(f"{k[:12]:>13s}" for k in KEYS))
    for name in TARGETS:
        v = P.get(name)
        if not v:
            continue
        parts, got = [], 0
        for sh in v.get("shards") or []:
            p = pathlib.Path("/root/autodl-tmp/corpus-v20") / name / sh["file"]
            if not p.is_file():
                continue
            arr = np.fromfile(p, dtype=np.uint16)
            take = min(len(arr), N - got)
            parts.append(arr[:take])
            got += take
            if got >= N:
                break
        if not parts:
            print(f"{name:16s}  (读不到)")
            continue
        text = TOK.decode(np.concatenate(parts).astype(np.int32).tolist(),
                          skip_special_tokens=True)
        c = {k: text.count(k) for k in KEYS}
        print(f"{name:16s}{got:>10,}  " + " ".join(f"{c[k]:>13d}" for k in KEYS))
        del text


if __name__ == "__main__":
    main()
