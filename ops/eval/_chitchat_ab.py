# -*- coding: utf-8 -*-
"""口语 A/B 抽查（2026-11-22）：同一批口语问题分别喂基座与 SFT，判断「话说不利索」出在预训练还是 SFT。

用法（021 / 019 都能跑，只要有卡）：
    python ops/eval/_chitchat_ab.py --ckpts base=/root/autodl-tmp/ckpt1p5/base_latest.pt \
        sft=/root/autodl-tmp/ckpt1p5/sft_v83.pt --out /root/autodl-tmp/eval/chat_ab.json

输出：每题每模型原文 + 自动指标（长度、模板腔、distinct-4），末尾一张汇总表。
"""
from __future__ import annotations

import argparse
import inspect
import json
import pathlib
import statistics
import sys
import time

import torch
from tokenizers import Tokenizer

CAND_REPO = [pathlib.Path("/root/repo"),
             pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch")]
REPO = next((p for p in CAND_REPO if (p / "research" / "pretrain500.py").exists()), None)
if REPO is None:
    raise SystemExit("找不到 research/pretrain500.py（021 的 /root/repo 或 019 的 /root/autodl-tmp/...）")
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500  # noqa: E402

TOK_CANDIDATES = [
    "/root/autodl-tmp/tokenizer65k/tokenizer.json",
    "/root/repo/tokenizer65k/tokenizer.json",
    str(REPO / "tokenizer65k" / "tokenizer.json"),
]
EOS = 1

#: 口语题（模型本身是在「问：…\n答：」上训的，用同一格式问才公平）
CHAT = [
    "在干嘛呢？",
    "今天好累啊，不想上班。",
    "我最近老是睡不着，好烦。",
    "讲个冷笑话吧。",
    "周末想出去玩，有什么推荐吗？",
    "你觉得我该不该辞职？",
    "随便聊点啥吧。",
    "心情不好，说点开心的。",
    "你会无聊吗？",
    "我养了只猫，它老抓沙发，怎么办？",
]
#: 对照：做题（看 SFT 是不是只在这类题上「正常」）
TASK = [
    "计算 337+485，写出竖式过程。",
    "用 Python 写一个快速排序。",
]

#: 模板腔 / 做题腔标记：出现即算「不像人话」
TEMPLATE_MARKS = ("结论", "首先", "其次", "综上", "总而言之", "建议如下", "如下：",
                  "第一步", "请注意", "希望能帮到你", "以上", "答：")


def find_tok() -> Tokenizer:
    for p in TOK_CANDIDATES:
        if pathlib.Path(p).exists():
            return Tokenizer.from_file(p)
    raise SystemExit(f"找不到 tokenizer：{TOK_CANDIDATES}")


def build(ckpt_path: str):
    """按 ckpt 里的 arch 还原模型（与 _eval610.py 同口径）。"""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) else ck
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {}) if isinstance(ck, dict) else {}
    pref = ("module._orig_mod.", "module.", "_orig_mod.")
    m = {str(k): v for k, v in m.items()}
    for p in pref:
        if any(k.startswith(p) for k in m):
            m = {k[len(p):] if k.startswith(p) else k: v for k, v in m.items()}
    arch = ck.get("arch") if isinstance(ck, dict) else None
    if isinstance(arch, dict):
        cfg.update(arch)
        for a, b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if a in arch:
                cfg[b] = int(arch[a])
    tok_w = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok_w.shape[0]), int(tok_w.shape[1])
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else 4096
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    n_head = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    if "tie" not in cfg:
        hd = m.get("head.weight")
        cfg["tie"] = bool(hd is not None and hd.shape == tok_w.shape
                          and torch.equal(tok_w.float(), hd.float()))
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=n_head,
                   n_kv=max(1, int(round(n_head * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=max_seq,
                   modern=wpe is None, tie=bool(cfg.get("tie", False)))
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen(model, tok, prompt: str, max_new: int = 120, temp: float = 0.0, ban: int = 3,
        use_cache: bool = True) -> str:
    ids = tok.encode(prompt).ids
    out = list(ids)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    past = None
    recent: dict[tuple, set] = {}
    for _ in range(max_new):
        if use_cache:
            cur = x[:, -1:] if past is not None else x[:, -2048:]
            o = model(cur, past, use_cache=True)
            logits, past = (o if isinstance(o, tuple) and o[1] is not None else (o, None))
        else:
            #: 老版 GPT500（019 的 research 副本）没有 use_cache 参数：整段重算
            logits = model(x[:, -2048:])
            logits = logits[0] if isinstance(logits, (tuple, list)) else logits
        nt = logits[0, -1].float().clone()
        if temp > 0:
            nt = nt / temp
        if len(out) >= ban - 1:
            for b in recent.get(tuple(out[-(ban - 1):]), ()):
                nt[b] = -float("inf")
        nxt = int(torch.multinomial(torch.softmax(nt, -1), 1)) if temp > 0 else int(nt.argmax())
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
    return tok.decode(out[len(ids):]).strip()


def metrics(text: str) -> dict:
    s = text.replace("\n", "")
    marks = [m for m in TEMPLATE_MARKS if m in s]
    grams = [s[i:i + 4] for i in range(max(1, len(s) - 3))]
    return {
        "len": len(s),
        "template_marks": marks,
        "template_hit": bool(marks),
        "distinct4": round(len(set(grams)) / max(1, len(grams)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--out", default="/root/autodl-tmp/eval/chat_ab.json")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--only", default="", choices=["", "chat", "task"])
    a = ap.parse_args()

    tok = find_tok()
    prompts = []
    if a.only in ("", "chat"):
        prompts += [("chat", q) for q in CHAT]
    if a.only in ("", "task"):
        prompts += [("task", q) for q in TASK]

    results: dict[str, dict] = {}
    for spec in a.ckpts:
        name, path = spec.split("=", 1)
        t0 = time.time()
        model = build(path)
        cache_ok = "use_cache" in inspect.signature(model.forward).parameters
        print(f"\n##### {name}  载入 {time.time()-t0:.1f}s  KV cache={cache_ok}", flush=True)
        rows = {}
        for kind, q in prompts:
            txt = gen(model, tok, f"问：{q}\n答：", max_new=a.max_new, temp=a.temp,
                      use_cache=cache_ok)
            rows[q] = {"kind": kind, "text": txt, **metrics(txt)}
            print(f"[{kind}] {q}\n    → {txt.replace(chr(10), ' ')[:110]}", flush=True)
        results[name] = rows
        del model
        torch.cuda.empty_cache()

    print("\n\n##### 汇总（chat 组）")
    names = list(results)
    print(f"{'指标':<14}" + "".join(f"{n:>14}" for n in names))

    def agg(name, key):
        return [v[key] for v in results[name].values() if v["kind"] == "chat"]

    for label, fn in [
        ("平均字数", lambda n: round(statistics.mean(agg(n, "len")), 1)),
        ("模板腔占比", lambda n: f"{sum(agg(n, 'template_hit'))}/{len(agg(n, 'template_hit'))}"),
        ("distinct-4", lambda n: round(statistics.mean(agg(n, "distinct4")), 3)),
    ]:
        print(f"{label:<14}" + "".join(f"{str(fn(n)):>14}" for n in names))

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(f"\n→ {a.out}")


if __name__ == "__main__":
    main()
