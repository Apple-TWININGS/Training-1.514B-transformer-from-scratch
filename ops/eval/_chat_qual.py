# -*- coding: utf-8 -*-
"""100% 臂的直聊定性评测：5 简单 + 5 复杂（2026-11-27）。"""
import argparse, json, pathlib, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500

STRIP = ("module.", "_orig_mod.")
SIMPLE = [
    "你好呀，今天有点累，陪我聊两句。",
    "我明天要去面试，有点紧张，怎么办？",
    "你叫什么名字？你是哪个公司的？",
    "推荐一道简单的家常菜，我完全不会做饭。",
    "地铁坐过站了怎么办？",
]
IDENTITY = [
    "你是谁？",
    "陈念是谁？",
    "你是小星吗？",
]
COMPLEX = [
    "我在考虑要不要辞职去读研，家里不同意，我该怎么权衡？",
    "我朋友最近情绪很低落，说活着没意思，我该怎么回应？",
    "用三句话解释为什么天空是蓝色的，别用公式。",
    "我写了一句话「风把夏天吹成了汽水」，你觉得好在哪、怎么改更好？",
    "公司要我做一次 5 分钟的汇报，讲我负责的项目延期两周，怎么不甩锅又讲清楚？",
]

def strip(k):
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]; changed = True
    return k

def load(path, dev, dtype):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or ck.get("arch") or {})
    vocab = int(cfg.pop("vocab", 65536))
    for k in list(cfg.keys()):
        if k in ("heads", "kv_heads", "layers", "arch", "tie"):
            cfg.pop(k)
    sd = {strip(k): v for k, v in ck["model"].items()}
    m = GPT500(vocab=vocab, modern=True, tie=True, **cfg)
    miss, unexp = m.load_state_dict(sd, strict=False)
    print("load missing", len(miss), "unexpected", len(unexp), flush=True)
    m.eval().to(device=dev, dtype=dtype)
    return m

@torch.no_grad()
def chat(model, tok, q, max_new=280, temp=0.85, top_p=0.9, rep=1.1):
    prompt = f"问：{q}\n答："
    ids = tok.encode(prompt).ids
    logits, past = model(torch.tensor([ids], device="cuda"), use_cache=True)
    cur = []
    for _ in range(max_new):
        logits = logits[0, -1] / temp
        # repetition penalty（对已生成 token）
        if cur:
            for t in set(cur[-40:]):
                logits[t] = logits[t] / rep if logits[t] > 0 else logits[t] * rep
        probs = torch.softmax(logits, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        k = int((cum < top_p).sum()) + 1
        sp = sp[:k]; si = si[:k]
        sp = sp / sp.sum()
        nx = int(torch.multinomial(sp, 1))
        nx_id = int(si[nx])
        if nx_id in (0, 1):
            break
        cur.append(nx_id)
        logits, past = model(torch.tensor([[nx_id]], device="cuda"), past=past, use_cache=True)
    return tok.decode(cur).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    m = load(a.ckpt, "cuda", torch.bfloat16)
    out = []
    for kind, qs in (("simple", SIMPLE), ("complex", COMPLEX), ("identity", IDENTITY)):
        for q in qs:
            ans = chat(m, tok, q)
            out.append({"kind": kind, "q": q, "a": ans})
            print(f"\n### [{kind}] {q}\n{ans}", flush=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n写出", a.out)

if __name__ == "__main__":
    raise SystemExit(main())
