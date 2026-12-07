# -*- coding: utf-8 -*-
"""P2 v1: doc field extraction with non-empty gold, low lr, dense checkpoints, optional caption replay."""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402
from ops.vlm.projector import VisionProjector, LoRALinear  # noqa: E402
from ops.vlm.tiling import split_image  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import AutoImageProcessor, SiglipModel  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SIGLIP = "google/siglip-so400m-patch14-384"
STRIP = ("module.", "_orig_mod.", "module._orig_mod.")
IGNORE = -100
LM_PROMPT = "这张图片拍的是什么？"
LM_ANSWER = "这是{label}。"


def strip(k):
    ch = True
    while ch:
        ch = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]
                ch = True
    return k


def load_backbone(path, dev, dtype):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    arch = dict(ck.get("arch") or {})
    sd = {strip(k): v for k, v in ck["model"].items() if torch.is_tensor(v)}
    tok_w = sd["tok_emb.weight"]
    vocab = int(ck.get("vocab") or arch.get("vocab") or tok_w.shape[0])
    d = int(arch.get("d") or tok_w.shape[1])
    layers = int(arch.get("n_layer") or arch.get("layers") or 0)
    if not layers:
        while f"blocks.{layers}.ln1.weight" in sd:
            layers += 1
    n_head = int(arch.get("n_head") or arch.get("heads") or 16)
    n_kv = int(arch.get("n_kv") or arch.get("kv_heads") or 4)
    hidden = int(arch.get("hidden") or sd["blocks.0.mlp.w1.weight"].shape[0])
    max_seq = int(arch.get("max_seq") or 4096)
    m = GPT500(vocab=vocab, d=d, n_layer=layers, n_head=n_head, n_kv=n_kv,
               hidden=hidden, max_seq=max_seq, modern=True, tie=True)
    m.load_state_dict(sd, strict=False)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device=dev, dtype=dtype), {"d": d, "layers": layers}


def inject_lora(model, r=8, alpha=16.0):
    n = 0
    for b in model.blocks:
        for attr, names in (("attn", ("wq", "wk", "wv", "wo")), ("mlp", ("w1", "w2", "w3"))):
            sub = getattr(b, attr)
            for nm in names:
                lin = getattr(sub, nm)
                if isinstance(lin, nn.Linear):
                    setattr(sub, nm, LoRALinear(lin, r=r, alpha=alpha))
                    n += 1
    return n


def make_sample(model, proj, enc, proc, tok, tiles, prompt, answer, max_ans=140):
    vis = []
    for t in tiles:
        pix = proc(images=[t], return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
        vis.append(proj(enc.vision_model(pixel_values=pix).last_hidden_state)[0])
    vis = torch.cat(vis, 0)
    pid = tok.encode(prompt).ids
    aid = tok.encode(answer).ids[:max_ans] + [1]
    ids = pid + aid
    txt = model.tok_emb(torch.tensor(ids, device="cuda"))
    emb = torch.cat([vis, txt], 0).unsqueeze(0)
    labels = torch.full((1, emb.shape[1]), IGNORE, dtype=torch.long)
    labels[0, vis.shape[0] + len(pid): vis.shape[0] + len(pid) + len(aid)] = torch.tensor(aid)
    return emb, labels.to("cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--landmark", default="/root/autodl-tmp/vlm_scene/landmark/landmark_pairs.jsonl")
    ap.add_argument("--replay", type=float, default=0.1)
    ap.add_argument("--proj-init", default="/root/autodl-tmp/vlm_data/projector_vsft_1126.pt")
    ap.add_argument("--lora-init", default="/root/autodl-tmp/vlm_data/lora_vsft_1126.pt")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/vlm_data/doc_v1")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr-proj", type=float, default=5e-5)
    ap.add_argument("--lr-lora", type=float, default=3e-5)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--max-ans", type=int, default=140)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=20)
    a = ap.parse_args()
    outd = pathlib.Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(TOK)
    model, cfg = load_backbone(a.ckpt, "cuda", torch.bfloat16)
    inject_lora(model)
    model = model.to("cuda", dtype=torch.bfloat16)
    enc = SiglipModel.from_pretrained(SIGLIP, torch_dtype=torch.bfloat16).to("cuda").eval()
    proc = AutoImageProcessor.from_pretrained(SIGLIP)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size, hidden=4096,
                           out_dim=cfg["d"], depth=2).to("cuda").to(torch.bfloat16)
    ps = torch.load(a.proj_init, map_location="cuda", weights_only=False)
    proj.load_state_dict(ps["projector"] if isinstance(ps, dict) and "projector" in ps else ps)
    if a.lora_init and pathlib.Path(a.lora_init).exists():
        sd = torch.load(a.lora_init, map_location="cpu", weights_only=False)
        st = sd["lora"] if isinstance(sd, dict) and "lora" in sd else sd
        model.load_state_dict(st, strict=False)
    proj.train()

    rows = [json.loads(l) for l in open(pathlib.Path(a.data) / "train.jsonl", encoding="utf-8")]
    lm = []
    if a.replay > 0 and pathlib.Path(a.landmark).exists():
        lm = [json.loads(l) for l in open(a.landmark, encoding="utf-8")]
        print("replay landmark", len(lm), flush=True)
    random.seed(20261216)
    params = [p for p in proj.parameters()] + [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": [p for p in proj.parameters()], "lr": a.lr_proj},
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": a.lr_lora},
    ], betas=(0.9, 0.95), weight_decay=0.0)
    from PIL import Image
    step = 0
    t0 = time.time()
    loss_acc = 0.0
    while step < a.steps:
        embs, labs = [], []
        for _ in range(a.batch):
            if lm and random.random() < a.replay:
                r = random.choice(lm)
                img = Image.open(r["image"]).convert("RGB")
                tiles = split_image(img, 1, 384)
                prompt = LM_PROMPT
                answer = LM_ANSWER.format(label=r["label"])
            else:
                r = random.choice(rows)
                img = Image.open(pathlib.Path(a.data) / r["image"]).convert("RGB")
                tiles = split_image(img, a.tiles, 384)
                prompt = r["prompt"]
                answer = r["answer"]
            e, l = make_sample(model, proj, enc, proc, tok, tiles, prompt, answer, a.max_ans)
            embs.append(e); labs.append(l)
        mx = max(e.shape[1] for e in embs)
        embs = [F.pad(e, (0, 0, 0, mx - e.shape[1])) for e in embs]
        labs = [F.pad(l, (0, mx - l.shape[1]), value=IGNORE) for l in labs]
        emb = torch.cat(embs, 0); labels = torch.cat(labs, 0)
        logits = model(torch.zeros(emb.shape[0], emb.shape[1], dtype=torch.long, device="cuda"),
                       inputs_embeds=emb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.reshape(-1),
                               ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        loss_acc += float(loss)
        step += 1
        if step % a.log_every == 0:
            print(f"step {step}/{a.steps} loss {loss_acc/a.log_every:.4f} {step/(time.time()-t0):.2f} it/s", flush=True)
            loss_acc = 0.0
        if step % a.save_every == 0:
            torch.save({"projector": proj.state_dict()}, outd / f"proj_{step:03d}.pt")
            torch.save({"lora": {k: v for k, v in model.state_dict().items() if ".A" in k or ".B" in k},
                        "r": 8, "alpha": 16.0}, outd / f"lora_{step:03d}.pt")
            print("saved", step, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
