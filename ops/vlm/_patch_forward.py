# -*- coding: utf-8 -*-
"""给 GPT500.forward 加可选 inputs_embeds（视觉 prefix 用）。幂等。"""
from __future__ import annotations

import pathlib

P = pathlib.Path("<HOME>/repo/research/pretrain500.py")

OLD_SIG = "    def forward(self, idx, past=None, use_cache: bool = False):"
NEW_SIG = "    def forward(self, idx, past=None, use_cache: bool = False, inputs_embeds=None):"

OLD_BODY = "\n".join([
    "        B, T = idx.shape",
    "        if T > self.max_seq:",
    '            raise ValueError(f"序列 {T} 超过 max_seq {self.max_seq}")',
    "        start_pos = int(past[0][0].size(-2)) if past is not None else 0",
    "        if start_pos + T > self.max_seq:",
    '            raise ValueError(f"序列 {start_pos + T} 超过 max_seq {self.max_seq}")',
    "        x = self.tok_emb(idx)",
])

NEW_BODY = "\n".join([
    "        if inputs_embeds is not None:",
    "            x = inputs_embeds",
    "            B, T = x.shape[0], x.shape[1]",
    "        else:",
    "            x = None",
    "            B, T = idx.shape",
    "        if T > self.max_seq:",
    '            raise ValueError(f"序列 {T} 超过 max_seq {self.max_seq}")',
    "        start_pos = int(past[0][0].size(-2)) if past is not None else 0",
    "        if start_pos + T > self.max_seq:",
    '            raise ValueError(f"序列 {start_pos + T} 超过 max_seq {self.max_seq}")',
    "        if x is None:",
    "            x = self.tok_emb(idx)",
])


def main() -> int:
    t = P.read_text(encoding="utf-8")
    if "inputs_embeds=None" in t:
        print("already patched")
        return 0
    if OLD_SIG not in t:
        print("SIG anchor not found")
        return 1
    t = t.replace(OLD_SIG, NEW_SIG, 1)
    if OLD_BODY not in t:
        print("BODY anchor not found")
        return 1
    t = t.replace(OLD_BODY, NEW_BODY, 1)
    P.write_text(t, encoding="utf-8")
    print("forward patched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
