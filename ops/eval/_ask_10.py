"""1.5B base 问答抽样（直接用 GPT500 + KV cache 增量解码）

模型：latest_84500.pt（step 84,500 / 16.6B token）· 纯 base，未 SFT。
"""
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402

CKPT = "/root/autodl-tmp/latest_84500.pt"
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
STRIP = "module._orig_mod."

QUESTIONS = [
    "问：中国的首都是哪里？\n答：",
    "问：12 乘以 13 等于多少？\n答：",
    "问：为什么天空是蓝色的？\n答：",
    "问：用 Python 写一个判断回文数的函数。\n答：",
    "问：讲一个关于猫的短故事。\n答：",
    "Q: What is the capital of Indonesia?\nA:",
    "Q: Explain in one sentence why ice floats on water.\nA:",
    "Q: Apa ibu kota Indonesia?\nA:",
    "问：我最近压力很大，晚上睡不着。\n答：",
    "问：比较一下北京和上海的天气。\n答：",
]


def load(path: str, device: str = "cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    arch, vocab, sd = ck["arch"], ck["vocab"], ck["model"]
    if any(k.startswith(STRIP) for k in sd):
        sd = {k[len(STRIP):] if k.startswith(STRIP) else k: v for k, v in sd.items()}
    model = GPT500(vocab=vocab, modern=True, tie=True, **arch)
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    return model, int(ck.get("step", -1)), vocab


@torch.no_grad()
def sample(model, ids, device, max_new=80, temp=0.8, top_p=0.9, rep=1.15, eos=2):
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits, past = model(x, None, use_cache=True) if False else (None, None)
    #: prefill 整段题面
    out = model(x, None, use_cache=True)
    logits, past = out if isinstance(out, tuple) else (out, None)
    nxt_logits = logits[:, -1, :].float()
    gen = []
    for _ in range(max_new):
        lg = nxt_logits.clone()
        for t in set(gen):
            lg[0, t] = lg[0, t] / rep if lg[0, t] > 0 else lg[0, t] * rep
        probs = F.softmax(lg / temp, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sp, dim=-1)
        sp = sp * (cum - sp < top_p)
        sp = sp / sp.sum()
        tok = int(si.gather(-1, torch.multinomial(sp, 1)).item())
        if tok == eos:
            break
        gen.append(tok)
        step_in = torch.tensor([[tok]], dtype=torch.long, device=device)
        out = model(step_in, past, use_cache=True)
        logits, past = out if isinstance(out, tuple) else (out, past)
        nxt_logits = logits[:, -1, :].float()
    return gen


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    model, step, vocab = load(CKPT)
    print(f"\n模型 step {step} · vocab {vocab} · cuda\n" + "=" * 72, flush=True)
    torch.manual_seed(1234)
    for i, q in enumerate(QUESTIONS, 1):
        ids = tok.encode(q).ids
        gen = sample(model, ids, "cuda")
        txt = tok.decode(gen, skip_special_tokens=True)
        print(f"\n[{i}] {q.strip()}", flush=True)
        print("    →", txt.replace("\n", " ").strip()[:380], flush=True)
    print("\n" + "=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
