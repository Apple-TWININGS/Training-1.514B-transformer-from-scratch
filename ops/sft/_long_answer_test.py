# -*- coding: utf-8 -*-
"""v7b 长答实测（GPU，2026-11-21）：三种提示下各能写多少字"""
import sys
import time

import torch

sys.path.insert(0, "/root/autodl-tmp/Training-a-transformer-from-scratch")
sys.path.insert(0, "/root/autodl-tmp/Training-a-transformer-from-scratch/research")
from pretrain500 import GPT500  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

ARCH = dict(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120,
            max_seq=4096, modern=True, tie=True)
CKPT = "/root/autodl-tmp/ours/sft_v7b.pt"

sd = torch.load(CKPT, map_location="cpu")
sd = sd.get("model") or sd.get("state_dict") or sd
sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
model = GPT500(**ARCH)
model.load_state_dict(sd, strict=False)
model = model.to("cuda:0", torch.bfloat16).eval()
tok = Tokenizer.from_file("/root/autodl-tmp/Training-a-transformer-from-scratch/tokenizer65k/tokenizer.json")


@torch.no_grad()
def gen(p: str, n: int = 400, temp=0.7, top_p=0.9) -> str:
    ids = tok.encode(p).ids
    x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    out = []
    for _ in range(n):
        logits = model(x)[:, -1, :].float()[0] / temp
        probs = torch.softmax(logits, -1)
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, 0)
        sp[cum - sp > top_p] = 0
        sp = sp / sp.sum()
        nxt = int(torch.multinomial(sp, 1))
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device="cuda:0")], dim=1)
        if nxt == 1:
            break
    return tok.decode(out)


PROMPTS = [
    ("① 普通提问", "问：用第一人称写一个关于镍铁厂夜班工人的故事。\n答："),
    ("② 要求详细", "问：用第一人称写一个关于镍铁厂夜班工人的故事，500 字以上，结尾要有反转。\n答："),
    ("③ 详答标记", "【详答】问：解释一下 RKEF 流程和原理，6-8 句话。\n答："),
]

for tag, p in PROMPTS:
    t0 = time.time()
    txt = gen(p)
    print(f"\n===== {tag}（{time.time()-t0:.0f}s · {len(txt)} 字）=====")
    print(txt[:900])
