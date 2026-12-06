# -*- coding: utf-8 -*-
"""Fixed VLM eval: projector (+LoRA), neutral prompts, strict hit + repetition metrics.

Modes:
  --images DIR          general scene images (vlm_probe), neutral prompt
  --landmark-pairs FILE landmark eval (NOTE: these are training images; report as in-train, not holdout)
"""
import argparse, json, pathlib, random, sys, torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500
from ops.vlm.projector import VisionProjector, LoRALinear
from tokenizers import Tokenizer
from transformers import AutoImageProcessor, SiglipModel

STRIP = ("module.", "_orig_mod.", "module._orig_mod.")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SIGLIP = "google/siglip-so400m-patch14-384"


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
    sd = {strip(k): v for k, v in ck["model"].items() if torch.is_tensor(v)}
    cfg = dict(ck.get("arch") or (ck.get("meta") or {}).get("arch_cfg") or {})
    tok_w = sd["tok_emb.weight"]
    vocab = int(ck.get("vocab") or cfg.get("vocab") or tok_w.shape[0])
    d = int(cfg.get("d") or tok_w.shape[1])
    layers = int(cfg.get("n_layer") or cfg.get("layers") or 0)
    if not layers:
        while f"blocks.{layers}.ln1.weight" in sd:
            layers += 1
    n_head = int(cfg.get("n_head") or cfg.get("heads") or 16)
    n_kv = int(cfg.get("n_kv") or cfg.get("kv_heads") or 4)
    hidden = int(cfg.get("hidden") or (sd["blocks.0.mlp.w1.weight"].shape[0] if "blocks.0.mlp.w1.weight" in sd else sd["blocks.0.mlp.fc.weight"].shape[0]))
    wpe = sd.get("wpe.weight")
    max_seq = int(cfg.get("max_seq") or (wpe.shape[0] if wpe is not None else 4096))
    m = GPT500(vocab=vocab, d=d, n_layer=layers, n_head=n_head, n_kv=n_kv,
               hidden=hidden, max_seq=max_seq, modern=wpe is None, tie=True)
    m.load_state_dict(sd, strict=False)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device=dev, dtype=dtype), {"d": d, "layers": layers}


def inject(model):
    n = 0
    for b in model.blocks:
        for sub_attr, names in (("attn", ("wq", "wk", "wv", "wo")), ("mlp", ("w1", "w2", "w3"))):
            sub = getattr(b, sub_attr)
            for nm in names:
                lin = getattr(sub, nm)
                if isinstance(lin, torch.nn.Linear):
                    setattr(sub, nm, LoRALinear(lin, r=8, alpha=16.0))
                    n += 1
    return n


_recent = {}


def _next_token(logits, cur, rp=1.3, ban=3, temp=0.0):
    nt = logits[0, -1].clone()
    if len(cur) >= ban - 1:
        pre = tuple(cur[-(ban - 1):])
        for b in _recent.get(pre, ()):
            nt[b] = -float("inf")
    nxt = int(nt.argmax())
    if len(cur) >= ban - 1:
        _recent.setdefault(tuple(cur[-(ban - 1):]), set()).add(nxt)
    return nxt


def describe(model, proj, enc, proc, tok, img, prompt, max_new=48, rp=1.3, ban=3, temp=0.0):
    global _recent
    pix = proc(images=[img], return_tensors="pt")["pixel_values"].cuda().to(torch.bfloat16)
    vis = proj(enc.vision_model(pixel_values=pix).last_hidden_state)
    pid = tok.encode(prompt).ids
    pe = model.tok_emb(torch.tensor(pid, device="cuda"))
    emb = torch.cat([vis[0], pe], 0).unsqueeze(0)
    logits, past = model(torch.zeros(1, emb.shape[1], dtype=torch.long, device="cuda"),
                         use_cache=True, inputs_embeds=emb)
    cur = []
    _recent = {}
    for _ in range(max_new):
        nx = _next_token(logits, cur, rp=rp, ban=ban, temp=temp)
        if nx in (0, 1):
            break
        cur.append(nx)
        logits, past = model(torch.tensor([[nx]], device="cuda"), past=past, use_cache=True,
                             inputs_embeds=model.tok_emb(torch.tensor([[nx]], device="cuda")))
    return tok.decode(cur).strip()


def rep_metrics(t):
    best = 1
    if len(t) >= 24:
        for i in range(0, len(t) - 8 + 1):
            c = t.count(t[i:i + 8])
            if c > best:
                best = c
    return best, round(100 * best / max(1, len(t) // 8), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--proj", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--images", default="")
    ap.add_argument("--landmark-pairs", default="")
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=48)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model, cfg = load_backbone(a.ckpt, "cuda", torch.bfloat16)
    n = inject(model)
    model = model.to("cuda", dtype=torch.bfloat16)
    if a.lora:
        sd = torch.load(a.lora, map_location="cpu", weights_only=False)
        st = sd["lora"] if isinstance(sd, dict) and "lora" in sd else sd
        miss = model.load_state_dict(st, strict=False)
        print("LoRA", n, "missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
    enc = SiglipModel.from_pretrained(SIGLIP, torch_dtype=torch.bfloat16).to("cuda").eval()
    proc = AutoImageProcessor.from_pretrained(SIGLIP)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size, hidden=4096,
                           out_dim=cfg["d"], depth=2).to("cuda").to(torch.bfloat16)
    ps = torch.load(a.proj, map_location="cuda", weights_only=False)
    proj.load_state_dict(ps["projector"] if isinstance(ps, dict) and "projector" in ps else ps)
    proj.eval()

    from PIL import Image
    res = {"ckpt": a.ckpt, "proj": a.proj, "lora": a.lora, "items": []}
    if a.images:
        prompt = "请用一句话描述这张图片。"
        for p in sorted(pathlib.Path(a.images).glob("*.jpg")):
            txt = describe(model, proj, enc, proc, tok, Image.open(p).convert("RGB"), prompt, a.max_new)
            best, rp = rep_metrics(txt)
            res["items"].append({"kind": "scene", "image": str(p), "text": txt, "len": len(txt),
                                 "rep_max": best, "rep_pct": rp})
            print("SCENE", p.name, "| rep", best, "|", txt[:120].replace("\n", " "), flush=True)
    if a.landmark_pairs:
        rows = [json.loads(l) for l in open(a.landmark_pairs, encoding="utf-8")]
        by = {}
        for r in rows:
            by.setdefault(r["label"], []).append(r)
        rnd = random.Random(7)
        picks = []
        for k, v in by.items():
            rnd.shuffle(v)
            picks += v[: a.per_class]
        prompt = "这张图片拍的是什么？请直接说出地标名称。"
        hit_strict = hit_any = 0
        for r in picks:
            txt = describe(model, proj, enc, proc, tok, Image.open(r["image"]).convert("RGB"), prompt, a.max_new)
            best, rp = rep_metrics(txt)
            strict = r["label"] in txt[:40]
            anyhit = r["label"] in txt
            hit_strict += int(strict)
            hit_any += int(anyhit)
            res["items"].append({"kind": "landmark", "label": r["label"], "image": r["image"],
                                 "text": txt, "strict": strict, "any": anyhit,
                                 "rep_max": best, "rep_pct": rp})
            print("LM", r["label"], "| strict", strict, "| any", anyhit, "| rep", best, "|", txt[:100].replace("\n", " "), flush=True)
        res["landmark_n"] = len(picks)
        res["hit_strict"] = hit_strict
        res["hit_any"] = hit_any
        print("LANDMARK", hit_strict, "/", len(picks), "(strict)", hit_any, "(any)", flush=True)

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
