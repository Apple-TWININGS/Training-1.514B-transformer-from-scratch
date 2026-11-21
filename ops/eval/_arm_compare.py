# -*- coding: utf-8 -*-
"""四臂横评（2026-11-21）：同一问题看谁答得更聪明"""
import sys

import torch

sys.path.insert(0, "/root/autodl-tmp/Training-a-transformer-from-scratch")
sys.path.insert(0, "/root/autodl-tmp/Training-a-transformer-from-scratch/research")
from pretrain500 import GPT500  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

ARCH = dict(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120,
            max_seq=4096, modern=True, tie=True)
TOK = "/root/autodl-tmp/Training-a-transformer-from-scratch/tokenizer65k/tokenizer.json"
CKPTS = {
    "v4(209)": "/root/autodl-tmp/ours/sft_v4.pt",
    "soft_v5(209)": "/root/autodl-tmp/ours/sft_demo_soft_v5.pt",
    "v6d(198)": "/root/autodl-tmp/ours/sft_v6d.pt",
    "v7b(197)": "/root/autodl-tmp/ours/sft_v7b.pt",
}
PROMPTS = [
    ("事实", "问：为什么高炉不能直接冶炼不锈钢？\n答："),
    ("推理", "问：一个班 8 小时，每吨镍铁耗电 4000 度，班产 30 吨，问每小时平均耗电多少度？\n答："),
    ("解释", "问：解释一下为什么 RKEF 要先做回转窑预还原。\n答："),
]
tok = Tokenizer.from_file(TOK)


@torch.no_grad()
def gen(model, p: str, n: int = 160, temp: float = 0.8) -> str:
    ids = tok.encode(p).ids
    x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    out = []
    for _ in range(n):
        logits = model(x)[:, -1, :].float()[0] / temp
        probs = torch.softmax(logits, -1)
        nxt = int(torch.multinomial(probs, 1))
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device="cuda:0")], dim=1)
        if nxt == 1:
            break
    return tok.decode(out)


for name, path in CKPTS.items():
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("model") or sd.get("state_dict") or sd
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model = GPT500(**ARCH)
    model.load_state_dict(sd, strict=False)
    model = model.to("cuda:0", torch.float32).eval()
    print(f"\n{'='*20} {name} {'='*20}")
    for tag, p in PROMPTS:
        txt = gen(model, p)
        print(f"\n[{tag}] {len(txt)} 字")
        print(txt[:260].replace("\n", " "))
    del model
    torch.cuda.empty_cache()
