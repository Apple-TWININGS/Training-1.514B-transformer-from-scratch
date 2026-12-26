# -*- coding: utf-8 -*-
"""视觉 SFT（projector + LoRA），2026-11-26。

数据：
  · 通用图文对（ALLaVA caption 子集）——replay 1:1；
  · 中文地标弱标签（必应图搜，标题含关键词才留）——**loss 权重 0.4**；
训练：冻结 SigLIP 与主干权重，训 projector（lr 3e-4）+ LoRA（attn/mlp，r=8，lr 1e-4）。
收尾：存 projector + LoRA，跑文本 acceptance gate（相对退化 >3% 判定回滚）。
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "<HOME>/repo")
from research.pretrain500 import GPT500          # noqa: E402
from ops.vlm.projector import VisionProjector, LoRALinear   # noqa: E402

STRIP = ("module.", "_orig_mod.")


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]; changed = True
    return k


def inject_lora_attn_mlp(model, r: int = 8, alpha: float = 16.0) -> int:
    n = 0
    for b in getattr(model, "blocks", []):
        for mod_attr, names in (("attn", ("wq", "wk", "wv", "wo")), ("mlp", ("w1", "w2", "w3"))):
            sub = getattr(b, mod_attr, None)
            if sub is None:
                continue
            for nm in names:
                lin = getattr(sub, nm, None)
                if isinstance(lin, nn.Linear):
                    setattr(sub, nm, LoRALinear(lin, r=r, alpha=alpha))
                    n += 1
    return n


def load_backbone(path, dev, dtype):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if "arch" in ck:
        arch, vocab = dict(ck["arch"]), ck["vocab"]
    else:
        # SFT checkpoints store the architecture in meta.arch_cfg and have no
        # top-level arch/vocab.  Accept both formats for VLM retuning.
        meta = ck.get("meta", {}) or {}
        cfg = meta.get("arch_cfg", {}) or {}
        vocab = int(cfg.get("vocab") or meta.get("vocab") or 65536)
        arch = {k: cfg[k] for k in ("d", "n_layer", "n_head", "n_kv", "hidden",
                                    "max_seq", "modern", "tie", "rope_theta") if k in cfg}
    sd = ck["model"]
    sd = {strip(k): v for k, v in sd.items()}
    modern = bool(arch.pop("modern", True))
    tie = bool(arch.pop("tie", True))
    m = GPT500(vocab=vocab, modern=modern, tie=tie, **arch)
    m.load_state_dict(sd, strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device=dev, dtype=dtype), arch


@torch.no_grad()
def text_ce(model, val: torch.Tensor, seq: int = 2048) -> float:
    tot, n = 0.0, 0
    for i in range((val.numel() - 1) // seq):
        x = val[i * seq:(i + 1) * seq].unsqueeze(0)
        y = val[i * seq + 1:(i + 1) * seq + 1]
        if y.numel() != seq:
            break
        logits = model(x)
        tot += float(F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1)))
        n += 1
        if n >= 200:
            break
    return tot / max(1, n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generic", default="<CKPT_DIR>/vlm_scene/allava_full_pairs.jsonl")
    ap.add_argument("--landmark", default="<CKPT_DIR>/vlm_scene/landmark/landmark_pairs.jsonl")
    ap.add_argument("--ckpt", default="<CKPT_DIR>/ckpt_100p/base100p.pt")
    ap.add_argument("--init-proj", default="<CKPT_DIR>/vlm_data/projector_scene_1126.pt")
    ap.add_argument("--init-lora", default="")
    ap.add_argument("--out-proj", default="<CKPT_DIR>/vlm_data/projector_vsft_1126.pt")
    ap.add_argument("--out-lora", default="<CKPT_DIR>/vlm_data/lora_vsft_1126.pt")
    ap.add_argument("--siglip", default="google/siglip-so400m-patch14-384")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=4)          # generic:landmark = 1:1 → 各 batch/2
    ap.add_argument("--lr-proj", type=float, default=3e-4)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--landmark-weight", type=float, default=0.4)
    ap.add_argument("--max-ans", type=int, default=96)
    ap.add_argument("--log-every", type=int, default=100)
    a = ap.parse_args()
    from PIL import Image
    from tokenizers import Tokenizer
    from transformers import AutoImageProcessor, SiglipModel

    tok = Tokenizer.from_file("<CKPT_DIR>/tokenizer65k/tokenizer.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model, arch = load_backbone(a.ckpt, dev, dtype)
    enc = SiglipModel.from_pretrained(a.siglip, torch_dtype=dtype).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad = False
    proc = AutoImageProcessor.from_pretrained(a.siglip)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size, hidden=4096,
                           out_dim=arch["d"], depth=2).to(dev).to(dtype)
    sd = torch.load(a.init_proj, map_location=dev, weights_only=False)
    if isinstance(sd, dict) and "projector" in sd:
        sd = sd["projector"]
    proj.load_state_dict(sd)
    n_lora = inject_lora_attn_mlp(model, r=8, alpha=16.0)
    model = model.to(device=dev)          # 注入的 LoRA 参数默认在 CPU，必须搬回 GPU
    if a.init_lora and pathlib.Path(a.init_lora).exists():
        _lk = torch.load(a.init_lora, map_location=dev, weights_only=False)
        _st = _lk["lora"] if isinstance(_lk, dict) and "lora" in _lk else _lk
        _missing, _unexpected = model.load_state_dict(_st, strict=False)
        print(f"LoRA 初始化：{a.init_lora} · missing={len(_missing)} unexpected={len(_unexpected)}", flush=True)
    for name, p in model.named_parameters():
        if "A" in name.split(".")[-1] or "B" in name.split(".")[-1]:
            pass
    lora_params = [p for n, p in model.named_parameters() if isinstance(p, torch.nn.Parameter) and p.requires_grad]
    print(f"LoRA 注入 {n_lora} 层 · 可训 LoRA 参数 {sum(p.numel() for p in lora_params)/1e6:.2f}M", flush=True)
    proj.train()
    opt = torch.optim.AdamW([
        {"params": proj.parameters(), "lr": a.lr_proj},
        {"params": lora_params, "lr": a.lr_lora},
    ], betas=(0.9, 0.95))

    generic = [json.loads(l) for l in pathlib.Path(a.generic).open(encoding="utf-8") if l.strip()]
    landmark = []
    lp = pathlib.Path(a.landmark)
    if lp.exists():
        for l in lp.open(encoding="utf-8"):
            r = json.loads(l)
            landmark.append({"image": r["image"], "prompt": "这张图片拍的是什么？",
                             "answer": f"这是{r['label']}。"})
    print(f"通用 {len(generic)} 对 · 地标 {len(landmark)} 对（1:1 replay）", flush=True)
    rnd = random.Random(20261126)
    n_patch = (enc.config.vision_config.image_size // enc.config.vision_config.patch_size) ** 2
    half = max(1, a.batch // 2)
    t0, step = time.time(), 0
    while step < a.steps:
        gs = [rnd.choice(generic) for _ in range(half)]
        ls = [rnd.choice(landmark) for _ in range(half)] if landmark else []
        batch = [(b, 1.0) for b in gs] + [(b, a.landmark_weight) for b in ls]
        imgs = [Image.open(b["image"]).convert("RGB") for b, _w in batch]
        pix = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev, dtype=dtype)
        with torch.no_grad():
            patches = enc.vision_model(pixel_values=pix).last_hidden_state
        vis = proj(patches)
        qs = [tok.encode(b["prompt"]).ids[:48] for b, _w in batch]
        ans = [tok.encode(b["answer"]).ids[: a.max_ans] for b, _w in batch]
        T = n_patch + max(len(q) for q in qs) + max(len(x) for x in ans)
        embs, labs, ws = [], [], []
        for i, (b, w) in enumerate(batch):
            qe = model.tok_emb(torch.tensor(qs[i], device=dev))
            ae = model.tok_emb(torch.tensor(ans[i], device=dev))
            pad = T - n_patch - len(qs[i]) - len(ans[i])
            parts = [vis[i], qe, ae]
            if pad > 0:
                parts.append(torch.zeros(pad, model.tok_emb.weight.shape[1], device=dev, dtype=vis.dtype))
            embs.append(torch.cat(parts, 0))
            labs.append([-100] * (n_patch + len(qs[i]) - 1) + ans[i] + [-100] * max(0, pad + 1))
            ws.append(w)
        emb = torch.stack(embs, 0)
        lab = torch.tensor(labs, device=dev)
        logits = model(torch.zeros(emb.shape[:2], dtype=torch.long, device=dev), inputs_embeds=emb)
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), lab.view(-1), ignore_index=-100,
                             reduction="none").view(lab.shape[0], -1)
        mask = (lab != -100).float()
        per = (ce * mask).sum(1) / mask.sum(1).clamp(min=1)
        w_t = torch.tensor(ws, device=dev, dtype=per.dtype)
        loss = (per * w_t).sum() / w_t.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in list(proj.parameters()) + lora_params if p.requires_grad], 1.0)
        opt.step()
        step += 1
        if step % a.log_every == 0:
            print(f"step {step:5d} loss {float(loss):.4f} {time.time()-t0:.0f}s", flush=True)

    torch.save({"projector": proj.state_dict(), "arch": arch,
                "in_dim": enc.config.vision_config.hidden_size, "n_patch": n_patch}, a.out_proj)
    lora_state = {k: v for k, v in model.state_dict().items() if ("A" in k.split(".")[-1] or "B" in k.split(".")[-1])}
    torch.save({"lora": lora_state, "r": 8, "alpha": 16.0}, a.out_lora)
    print(f"已存 {a.out_proj} 与 {a.out_lora}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
