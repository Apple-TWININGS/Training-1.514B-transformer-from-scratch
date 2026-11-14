# -*- coding: utf-8 -*-
"""ms9 在 300 题库内的执行正确率（抽 8 道）2026-11-14 16:00"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
CKPT = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/ckpt_arms500/armB_S16_B200k_ms9.pt"
EOS = 1

BANK = [
    ("sum_all", "返回列表 nums 所有元素之和", ["nums"], [([1, 2, 3],)], [6]),
    ("max_all", "返回列表 nums 里的最大值", ["nums"], [([1, 9, 3],)], [9]),
    ("sort_asc", "返回列表 nums 升序排序后的新列表", ["nums"], [([3, 1, 2],)], [[1, 2, 3]]),
    ("dedup", "去掉列表 nums 的重复元素并保持原顺序", ["nums"], [([1, 1, 2],)], [[1, 2]]),
    ("avg", "返回列表 nums 的平均值", ["nums"], [([1, 2, 3],)], [2.0]),
    ("first_k", "返回列表 xs 的前 k 个元素", ["xs", "k"], [([1, 2, 3], 2)], [[1, 2]]),
    ("count_c", "返回字符 c 在字符串 s 中出现的次数", ["s", "c"], [("banana", "a")], [3]),
    ("is_pal", "判断字符串 s 是否回文", ["s"], [("aba",), ("ab",)], [True, False]),
]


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
    model = build(CKPT)
    ok_n = 0
    for name, desc, params, args_list, exp_list in BANK:
        sig = f"def {name}({', '.join(params)}):"
        prompt = (f"用 Python 完成下面的题目。只输出代码，不要解释。\n题目：编写 Python 函数 {name}，{desc}。\n"
                  f"签名：{sig}\n答：\n```python\n")
        out = gen(model, tk, prompt)
        code = out.split("```")[0].strip()
        got, ok = None, False
        try:
            ns = {}
            exec(code, ns)
            fn = ns[name]
            got = [fn(*a) for a in args_list]
            ok = got == exp_list
        except Exception as exc:  # noqa: BLE001
            got = f"{type(exc).__name__}"
        ok_n += 1 if ok else 0
        print(f"  {name:<10}{'✅' if ok else '❌'}  {code.splitlines()[-1][:70] if code else '(空)'}", flush=True)
    print(f"\n=== 题库内抽样：{ok_n}/8 ===")


if __name__ == "__main__":
    main()
