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
    "v4": "/root/autodl-tmp/ours/sft_v4.pt",
    "v7b": "/root/autodl-tmp/ours/sft_v7b.pt",
}
PROMPTS = [
    ("睡觉", "问：人为什么要睡觉？\n答："),
    ("安慰", "问：朋友失恋了，怎么安慰他？\n答："),
    ("动物", "问：如果能变成一种动物，你想变成什么？为什么？\n答："),
    ("快乐", "问：怎样才能让自己快乐一点？\n答："),
]
tok = Tokenizer.from_file(TOK)


@torch.no_grad()
def gen(model, p, n=200, temp=0.8):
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
    m = GPT500(**ARCH)
    m.load_state_dict(sd, strict=False)
    m = m.to("cuda:0", torch.float32).eval()
    print(f"\n===== {name} =====")
    for tag, p in PROMPTS:
        txt = gen(m, p)
        print(f"\n[{tag}] {len(txt)} 字: {txt[:200].replace(chr(10), ' ')}")
    del m
    torch.cuda.empty_cache()
