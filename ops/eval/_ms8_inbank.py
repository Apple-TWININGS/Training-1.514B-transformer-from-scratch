# -*- coding: utf-8 -*-
"""ms8 在「教材内」任务上的执行正确率（2026-11-14 13:50）

目的：区分「背下来了」和「会推理」。
- 教材内（银行里的 6 道最简单的）：rev / is_even / sum_list / max3 / count_c / is_pal
- 教材外（LC Easy 20）：已经测过，0/20
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
CKPT = "/root/autodl-tmp/ckpt_arms500/armB_S16_B200k_ms8.pt"
EOS = 1

BANK = [
    ("反转字符串", "返回字符串 s 的逆序", "def rev(s):", [("hello",), ("ab",)], ["olleh", "ba"]),
    ("判偶数", "判断整数 n 是否为偶数", "def is_even(n):", [(2,), (3,)], [True, False]),
    ("求和", "返回列表 nums 所有元素之和", "def sum_list(nums):", [([1, 2, 3],), ([],)], [6, 0]),
    ("三数最大", "返回 a、b、c 三个数里的最大值", "def max3(a, b, c):", [(1, 5, 3)], [5]),
    ("字符计数", "返回字符 c 在字符串 s 中出现的次数", "def count_c(s, c):",
     [("banana", "a")], [3]),
    ("判回文", "判断字符串 s 是否回文", "def is_pal(s):", [("aba",), ("ab",)], [True, False]),
]

HEAD = "用 Python 完成下面的题目。只输出代码，不要解释。\n题目：编写 Python 函数 {name}，{desc}。\n签名：{sig}\n答：\n```python\n"


def build(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    tok_w = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok_w.shape[0]), int(tok_w.shape[1])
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
def gen(model, tk, prompt, max_new=120, ban=3):
    ids = tk.encode(prompt).ids
    out = list(ids)
    recent = {}
    for _ in range(max_new):
        x = torch.tensor([out[-2048:]], dtype=torch.long, device="cuda")
        lg = model(x)
        lg = lg[0] if isinstance(lg, tuple) else lg
        nt = lg[0, -1].clone()
        if len(out) >= ban - 1:
            for b in recent.get(tuple(out[-(ban - 1):]), ()):
                nt[b] = -float("inf")
        nxt = int(nt.argmax())
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
    return tk.decode(out[len(ids):]).strip()


def main():
    tk = Tokenizer.from_file(TOK)
    m = build(CKPT)
    ok_n = 0
    for name, desc, sig, args, exp in BANK:
        prompt = HEAD.format(name=sig.split("(")[0].replace("def ", ""), desc=desc, sig=sig)
        out = gen(m, tk, prompt, max_new=120)
        code = out.split("```")[0].strip()
        got, ok, err = None, False, ""
        try:
            ns = {}
            exec(code, ns)
            fn = ns[sig.split("(")[0].replace("def ", "")]
            got = fn(*args)
            ok = got == exp
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {str(exc)[:50]}"
        ok_n += 1 if ok else 0
        print(f"  {name:<8}{'✅' if ok else '❌'}  got={got} {err}", flush=True)
        print(f"      代码: {code[:110].replace(chr(10), ' | ')}", flush=True)
    print(f"\n=== ms8 教材内：{ok_n}/6 通过 ===")


if __name__ == "__main__":
    main()
