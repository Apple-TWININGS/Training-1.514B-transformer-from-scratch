# -*- coding: utf-8 -*-
"""实景盲盒评测（2026-11-26）：地标 40 张（每类 2 张）+ 通用场景 11 张。

判读：
  · 地标：输出里出现该地标关键词（或同义写法）记命中；
  · 场景：看描述是否合理（人读，不自动判分）；
  · 输出逐图结果 + 命中率。
用法（051）：
  python ops/vlm/_blindbox_eval.py --proj projector_vsft_1126.pt --lora lora_vsft_1126.pt
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500                 # noqa: E402
from ops.vlm.projector import VisionProjector, LoRALinear   # noqa: E402

STRIP = ("module.", "_orig_mod.")
LANDMARK = pathlib.Path("/root/autodl-tmp/vlm_scene/landmark/landmark_pairs.jsonl")
SCENE = pathlib.Path("/root/autodl-tmp/vlm_probe")


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]; changed = True
    return k


def load_backbone(path, dev, dtype):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"]
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or ck.get("arch") or {})
    vocab = int(cfg.pop("vocab", ck.get("vocab") or 65536))
    for _k in ("heads", "kv_heads", "layers", "arch", "modern", "tie", "tokenizer"):
        cfg.pop(_k, None)
    sd = {strip(k): v for k, v in sd.items()}
    m = GPT500(vocab=vocab, modern=True, tie=True, **cfg)
    m.load_state_dict(sd, strict=False)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device=dev, dtype=dtype), cfg


def inject(model):
    n = 0
    for b in model.blocks:
        for sub_attr, names in (("attn", ("wq", "wk", "wv", "wo")), ("mlp", ("w1", "w2", "w3"))):
            sub = getattr(b, sub_attr)
            for nm in names:
                lin = getattr(sub, nm)
                if isinstance(lin, torch.nn.Linear):
                    setattr(sub, nm, LoRALinear(lin, r=8, alpha=16.0)); n += 1
    return n


@torch.no_grad()
def _next_token(logits, cur, rp=1.3, ban=3, temp=0.0):
    lg = logits[0, -1].float().clone()
    if rp and rp > 1.0:
        for t in set(cur[-40:]):
            if lg[t] > 0:
                lg[t] = lg[t] / rp
            else:
                lg[t] = lg[t] * rp
    if ban and ban >= 2 and len(cur) >= ban - 1:
        tail = tuple(cur[-(ban - 1):])
        for i in range(len(cur) - ban + 1):
            if tuple(cur[i:i + ban - 1]) == tail:
                lg[cur[i + ban - 1]] = -1e9
    if temp and temp > 0:
        probs = torch.softmax(lg / temp, dim=-1)
        return int(torch.multinomial(probs, 1))
    return int(lg.argmax())


def describe(model, proj, enc, proc, tok, img, prompt, max_new=40, rp=1.3, ban=3, temp=0.0):
    pix = proc(images=[img], return_tensors="pt")["pixel_values"].cuda().to(torch.bfloat16)
    vis = proj(enc.vision_model(pixel_values=pix).last_hidden_state)
    pid = tok.encode(prompt).ids
    pe = model.tok_emb(torch.tensor(pid, device="cuda"))
    emb = torch.cat([vis[0], pe], 0).unsqueeze(0)
    logits, past = model(torch.zeros(1, emb.shape[1], dtype=torch.long, device="cuda"),
                         use_cache=True, inputs_embeds=emb)
    cur = []
    for _ in range(max_new):
        nx = _next_token(logits, cur, rp=rp, ban=ban, temp=temp)
        if nx in (0, 1):
            break
        cur.append(nx)
        logits, past = model(torch.tensor([[nx]], device="cuda"), past=past, use_cache=True,
                             inputs_embeds=model.tok_emb(torch.tensor([[nx]], device="cuda")))
    return tok.decode(cur).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_100p/base100p.pt")
    ap.add_argument("--proj", default="/root/autodl-tmp/vlm_data/projector_vsft_1126.pt")
    ap.add_argument("--lora", default="/root/autodl-tmp/vlm_data/lora_vsft_1126.pt")
    ap.add_argument("--siglip", default="google/siglip-so400m-patch14-384")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--rp", type=float, default=1.3)
    ap.add_argument("--ban", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--out", default="/root/autodl-tmp/eval/blindbox.json")
    a = ap.parse_args()
    from PIL import Image
    from tokenizers import Tokenizer
    from transformers import AutoImageProcessor, SiglipModel

    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    dev = "cuda"
    model, arch = load_backbone(a.ckpt, dev, torch.bfloat16)
    n = inject(model)
    model = model.to(device=dev, dtype=torch.bfloat16)
    sd = torch.load(a.lora, map_location="cpu", weights_only=False)
    state = sd["lora"] if isinstance(sd, dict) and "lora" in sd else sd
    miss = model.load_state_dict(state, strict=False)
    print(f"LoRA {n} 层 · missing={len(miss.missing_keys)} unexpected={len(miss.unexpected_keys)}", flush=True)
    enc = SiglipModel.from_pretrained(a.siglip,
                                      torch_dtype=torch.bfloat16).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained(a.siglip)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size, hidden=4096,
                           out_dim=arch["d"], depth=2).to(dev).to(torch.bfloat16)
    ps = torch.load(a.proj, map_location=dev, weights_only=False)
    proj.load_state_dict(ps["projector"] if isinstance(ps, dict) and "projector" in ps else ps)
    proj.eval()

    # 地标分层抽样
    rows = [json.loads(l) for l in LANDMARK.open(encoding="utf-8")] if LANDMARK.exists() else []
    by_class: dict[str, list] = {}
    for r in rows:
        by_class.setdefault(r["label"], []).append(r)
    rnd = random.Random(7)
    picks = []
    for k, v in by_class.items():
        rnd.shuffle(v)
        picks += v[: a.per_class]
    hit = 0
    out = []
    for r in picks:
        txt = describe(model, proj, enc, proc, tok, Image.open(r["image"]).convert("RGB"),
                       "这张图片拍的是什么？请说出地标名称。")
        ok = r["label"] in txt
        hit += int(ok)
        out.append({"kind": "landmark", "label": r["label"], "text": txt, "hit": ok,
                    "image": r["image"]})
        print(f"  [{'✓' if ok else '✗'}] {r['label']}: {txt[:80]}", flush=True)
    print(f"地标命中率: {hit}/{len(picks)}", flush=True)

    # 通用场景（11 张）
    scene = []
    for p in sorted(SCENE.glob("*.jpg")):
        txt = describe(model, proj, enc, proc, tok, Image.open(p).convert("RGB"),
                       "请用一句话描述这张图片。")
        scene.append({"kind": "scene", "label": p.stem, "text": txt, "image": str(p)})
        print(f"  [场景] {p.stem}: {txt[:80]}", flush=True)

    res = {"landmark_hit": hit, "landmark_n": len(picks),
           "landmark": out, "scene": scene}
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写出", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
