# -*- coding: utf-8 -*-
"""前缀约束实验 v2（快版）：只在 top-k 里筛合法 token，不扫 65k 词表（2026-11-14 12:20）"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
CKPT = "/root/autodl-tmp/ckpt_arms500/armB_S16_B200k_ms5.pt"
EOS = 1
BAD_CHARS = set("\n\r#<>{}`\\")

PROBS = [
    ("rev", "返回字符串 s 的逆序串。", "def rev(s):", [("hello",)], ["olleh"]),
    ("is_even", "判断整数 n 是否为偶数，返回布尔值。", "def is_even(n):", [(2,), (3,)], [True, False]),
    ("sum_list", "返回列表 nums 所有元素的和。", "def sum_list(nums):", [([1, 2, 3],), ([],)], [6, 0]),
    ("max3", "返回三个数 a,b,c 中的最大值。", "def max3(a, b, c):", [(1, 5, 3,), (-1, -2, -3)], [5, -1]),
    ("count_c", "返回字符 c 在字符串 s 中出现的次数。", "def count_c(s, c):", [(("banana", "a")), (("xyz", "q"),)], [3, 0]),
    ("is_pal", "判断字符串 s 是否回文，返回布尔值。", "def is_pal(s):", [("aba",), ("ab",)], [True, False]),
]


def build(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    tok = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
    wpe = m.get("wpe.weight")
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    nh = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=nh,
                   n_kv=max(1, int(round(nh * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=False)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen_expr(model, tk, prompt, max_new=20, topk=25):
    ids = tk.encode(prompt).ids
    out = list(ids)
    for _ in range(max_new):
        x = torch.tensor([out[-2048:]], dtype=torch.long, device="cuda")
        lg = model(x)
        lg = lg[0] if isinstance(lg, tuple) else lg
        logits = lg[0, -1].float()
        vals, idxs = torch.topk(logits, topk)
        chosen = None
        for v, i in zip(vals.tolist(), idxs.tolist()):
            if i == EOS:
                continue
            txt = tk.decode([i])
            if not txt or any(ch in BAD_CHARS for ch in txt):
                continue
            if any("\u4e00" <= ch <= "\u9fff" for ch in txt):
                continue
            chosen = i
            break
        if chosen is None:
            break
        out.append(chosen)
        txt = tk.decode(out[len(ids):])
        if txt.count("(") == 0 and txt.count(")") == 0 and len(txt) > 12:
            break
    return tk.decode(out[len(ids):]).strip()


def main():
    tk = Tokenizer.from_file(TOK)
    m = build(CKPT)
    ok_n = 0
    for name, desc, sig, args, exp in PROBS:
        expr = gen_expr(m, tk, f"{desc}\n{sig}\n    return ")
        expr_line = expr.split("\n")[0].strip()
        code = f"{sig}\n    return {expr_line}"
        got, ok = None, False
        try:
            ns = {}
            exec(code, ns)
            fn = ns[sig.split("(")[0].replace("def ", "")]
            got = [fn(*a) if isinstance(a, tuple) else fn(a) for a in args]
            ok = got == exp
        except Exception as exc:
            got = f"{type(exc).__name__}"
        ok_n += 1 if ok else 0
        print(f"  {name:<10}{'✅' if ok else '❌'}  return {expr_line[:40]:<40} got={got}", flush=True)
    print(f"\n=== 前缀约束+top-k 过滤：{ok_n}/6 通过 ===")


if __name__ == "__main__":
    main()
