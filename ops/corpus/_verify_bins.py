r"""校验合并后的 bin：EOS 边界、能否解码成人话、token 数是否与 state 一致。

只抽样（每片取头尾），不整片读。
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

EOS = 1
TOK = r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m\n336\tokenizer65k\tokenizer.json"


def main() -> int:
    from tokenizers import Tokenizer

    d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else r"D:\_gut_final\guten_books")
    tk = Tokenizer.from_file(TOK)
    state = json.loads((d / "state.json").read_text(encoding="utf-8"))
    print(f"{d.name}: {len(state['shards'])} 片 · {state['tokens']:,} token · "
          f"{state['docs']:,} 篇 · 与源 {'一致' if state['tokens'] == state['tokens_expected'] else '不一致'}")

    for sh in state["shards"][:2]:
        p = d / sh["file"]
        n = p.stat().st_size // 2
        head = np.fromfile(p, dtype="<u2", count=4000)
        tail = np.fromfile(p, dtype="<u2", count=4000, offset=(n - 4000) * 2)
        print(f"\n== {sh['file']} · {n:,} token ==")
        for tag, arr in (("head", head), ("tail", tail)):
            eos_pos = np.flatnonzero(arr == EOS)
            print(f"  {tag}: EOS 出现 {len(eos_pos)} 次，首个 EOS 位置 {eos_pos[0] if len(eos_pos) else '-'}")
            first = arr[: 600]
            print(f"  文本片段: {tk.decode(first.tolist(), skip_special_tokens=False)[:110]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
