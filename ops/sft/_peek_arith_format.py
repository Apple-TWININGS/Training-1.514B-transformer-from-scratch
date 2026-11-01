"""从 SFT 数据里取几条 arithmetic 样本，看它的真实 prompt/answer 格式。

目的：r22L 对 `问：12 + 7 等于多少？\n答：` 会立刻 EOS，说明格式不匹配；
要按它训练时的格式发问，才能采到有对有错的样本（DPO 需要）。
"""
from __future__ import annotations

import json
import pathlib

D = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")
files = sorted(D.glob("sft-qa5-*.json"))


def main():
    shown = 0
    for p in files[:20]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        items = d.get("sft") or []
        for it in items:
            if str(it.get("subject")) not in ("arith", "wordprob"):
                continue
            print(f"--- {p.name} · subject={it.get('subject')} · kind={it.get('kind')} ---")
            print("PROMPT:", str(it.get("prompt"))[:300].replace("\n", "\\n"))
            print("ANSWER:", str(it.get("answer"))[:200].replace("\n", "\\n"))
            print()
            shown += 1
            if shown >= 6:
                return
        if shown >= 6:
            break
    if shown == 0:
        print("没找到 arith/wordprob 样本（可能都在别的文件里）")


if __name__ == "__main__":
    main()
