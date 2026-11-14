# -*- coding: utf-8 -*-
"""复读率测量：基座 vs ms5/ms10/ms11（2026-11-15 05:00）

指标（都用贪心解码，避免温度噪声）：
  distinct-1/2/3   不同 n-gram 占比（越高越不重复）
  rep8             落在"重复 8-gram 循环"里的 token 占比
  longest          最长重复子串（字符）占全文比
"""
from __future__ import annotations

import json
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402
from tokenizers import Tokenizer            # noqa: E402

TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
EOS = 1
CK = "/root/autodl-tmp/ckpt_arms500"
ARMS = {
    "S16_base": f"{CK}/M500L_S16.pt",
    "ms5": f"{CK}/armB_S16_B200k_ms5.pt",
    "ms10": f"{CK}/armB_S16_B200k_ms10.pt",
    "ms11": f"{CK}/armB_S16_B300k_ms11.pt",
}
QS = [
    "介绍一下杭州", "解释什么是复利", "如何写好一份简历", "讲一个关于勇气的故事",
    "什么是碳中和", "怎么练习跑步", "解释一下机器学习", "推荐三本历史书",
]


def build(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    wpe = m.get("wpe.weight")
    L = 0
    while f"blocks.{L}.ln1.weight" in m:
        L += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    nh = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=int(m["tok_emb.weight"].shape[0]), d=int(m["tok_emb.weight"].shape[1]),
                   n_layer=L, n_head=nh,
                   n_kv=max(1, int(round(nh * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=False)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen(model, prompt, n=128, ban=3):
    ids = TOK.encode(prompt).ids
    out = list(ids)
    recent = {}
    for _ in range(n):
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
    return TOK.decode(out[len(ids):]).strip()


def metrics(txt: str) -> dict:
    toks = list(txt)
    def dn(n):
        g = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        return len(set(g)) / max(1, len(g))
    #: 重复 8-gram 循环
    g8 = [tuple(toks[i:i + 8]) for i in range(len(toks) - 7)]
    cnt = {}
    for g in g8:
        cnt[g] = cnt.get(g, 0) + 1
    in_loop = sum(1 for g in g8 if cnt[g] > 1) / max(1, len(g8))
    #: 最长重复子串（O(n^2) 字符级，文本 ≤600 字，够用）
    best = 0
    for i in range(len(txt)):
        for j in range(i + 1, len(txt)):
            k = 0
            while j + k < len(txt) and txt[i + k] == txt[j + k]:
                k += 1
            best = max(best, k)
    return {"ch": len(txt), "d1": round(dn(1), 3), "d2": round(dn(2), 3),
            "d3": round(dn(3), 3), "rep8": round(in_loop, 3),
            "longest": round(best / max(1, len(txt)), 3)}


def main() -> int:
    res = {}
    for arm, path in ARMS.items():
        model = build(path)
        rows = []
        for q in QS:
            a = gen(model, "问：" + q + "\n答：")
            rows.append(metrics(a))
        agg = {k: round(sum(r[k] for r in rows) / len(rows), 3)
               for k in ("d1", "d2", "d3", "rep8", "longest")}
        res[arm] = agg
        print(f"{arm:<9} distinct1 {agg['d1']:.3f} · d2 {agg['d2']:.3f} · d3 {agg['d3']:.3f} · "
              f"8gram重复 {agg['rep8']*100:.1f}% · 最长重复 {agg['longest']*100:.1f}%", flush=True)
        del model
        torch.cuda.empty_cache()
    open("/root/_rep_report.json", "w").write(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
