# -*- coding: utf-8 -*-
"""Go-Code-Large（ajibawa）→ raw：过滤后转成我们的 jsonl.gz。

它是 `{"code": ..., "language": "Go"}` 形态、8 片 1.66 GB，但和 C++ 那份一样多是教学片段。
过滤规则（针对 Go 的"工程味"）：
    ① 长度 ≥ 500 字符；② 必须有 `func ` + (`package ` 或 `import`)；
    ③ 至少两项 Go 惯用特征（`chan `、`go func`、`context.`、`defer `、`sync.`、`error`）；
    ④ 丢掉 testdata/examples/生成文件。
"""
from __future__ import annotations

import gzip
import json
import pathlib

SRC = pathlib.Path("/root/autodl-tmp/raw_extra")
OUT = pathlib.Path("/root/autodl-tmp/raw/go_ajibawa.jsonl.gz")
HINTS = ("chan ", "go func", "context.", "defer ", "sync.", "error", "select {", "interface{")


def main() -> int:
    files = sorted(SRC.glob("go_only_*.jsonl"))
    print(f"{len(files)} 片")
    kept = seen = 0
    chars = 0
    with gzip.open(OUT, "at", encoding="utf-8") as f:
        for p in files:
            n = 0
            with p.open(encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    seen += 1
                    try:
                        code = json.loads(line).get("code") or ""
                    except json.JSONDecodeError:
                        continue
                    if len(code) < 500:
                        continue
                    if "func " not in code or ("package " not in code and "import" not in code):
                        continue
                    if sum(1 for h in HINTS if h in code) < 2:
                        continue
                    f.write(json.dumps({"lang": "go", "code": code}, ensure_ascii=False) + "\n")
                    kept += 1
                    n += 1
                    chars += len(code)
            print(f"  {p.name}: 留 {n:,}", flush=True)
    print(f"{seen:,} → {kept:,}（{kept/max(1,seen)*100:.1f}%）· {chars/1e9:.2f}B 字符 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
