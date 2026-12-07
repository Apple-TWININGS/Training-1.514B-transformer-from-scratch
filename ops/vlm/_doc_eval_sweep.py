# -*- coding: utf-8 -*-
"""Sweep P2 checkpoints on a small held-out subset: load models once, swap proj/lora states."""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re
import sys

import torch

sys.path.insert(0, "/root/repo")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _eval_fixed import inject, load_backbone  # noqa: E402
from ops.vlm.projector import VisionProjector  # noqa: E402
from ops.vlm.tiling import split_image  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import AutoImageProcessor, SiglipModel  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SIGLIP = "google/siglip-so400m-patch14-384"
_recent = {}


def norm(s):
    return re.sub(r"[\s\u3000,，.。:：;；()（）【】\[\]“”\"'、/\\\-_]", "", str(s).lower())


def next_token(logits, cur, ban=3):
    nt = logits[0, -1].clone()
    if len(cur) >= ban - 1:
        pre = tuple(cur[-(ban - 1):])
        for b in _recent.get(pre, ()):
            nt[b] = -float("inf")
    nxt = int(nt.argmax())
    if len(cur) >= ban - 1:
        _recent.setdefault(tuple(cur[-(ban - 1):]), set()).add(nxt)
    return nxt


@torch.no_grad()
def describe(model, proj, enc, proc, tok, tiles, prompt, max_new=160):
    global _recent
    _recent = {}
    vis_parts = []
    for im in tiles:
        pix = proc(images=[im], return_tensors="pt")["pixel_values"].cuda().to(torch.bfloat16)
        vis_parts.append(proj(enc.vision_model(pixel_values=pix).last_hidden_state)[0])
    vis = torch.cat(vis_parts, 0).unsqueeze(0)
    pid = tok.encode(prompt).ids
    pe = model.tok_emb(torch.tensor(pid, device="cuda"))
    emb = torch.cat([vis[0], pe], 0).unsqueeze(0)
    logits, past = model(torch.zeros(1, emb.shape[1], dtype=torch.long, device="cuda"),
                         use_cache=True, inputs_embeds=emb)
    cur = []
    for _ in range(max_new):
        nx = next_token(logits, cur)
        if nx in (0, 1):
            break
        cur.append(nx)
        logits, past = model(torch.tensor([[nx]], device="cuda"), past=past, use_cache=True,
                             inputs_embeds=model.tok_emb(torch.tensor([[nx]], device="cuda")))
    return tok.decode(cur).strip()


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def score_page(gold, pred):
    fields = {}
    for f in ("parties", "amount", "dates", "contract_no", "clauses"):
        g = [x for x in (gold.get(f) or []) if str(x).strip()]
        if not g:
            continue
        p = pred.get(f) if isinstance(pred, dict) else None
        ptext = norm(" | ".join(p) if isinstance(p, list) else str(p or ""))
        hits = sum(1 for x in g if norm(x) and norm(x) in ptext)
        fields[f] = {"n_gold": len(g), "hits": hits, "ok": hits == len(g)}
    if not fields:
        return None
    return {"fields": fields, "page_score": sum(1 for v in fields.values() if v["ok"]) / len(fields)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=160)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model, cfg = load_backbone(a.ckpt, "cuda", torch.bfloat16)
    inject(model)
    model = model.to("cuda", dtype=torch.bfloat16).eval()
    enc = SiglipModel.from_pretrained(SIGLIP, torch_dtype=torch.bfloat16).to("cuda").eval()
    proc = AutoImageProcessor.from_pretrained(SIGLIP)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size, hidden=4096,
                           out_dim=cfg["d"], depth=2).to("cuda").to(torch.bfloat16)

    data = pathlib.Path(a.data)
    rows = [json.loads(l) for l in open(data / "gold.jsonl", encoding="utf-8")][: a.n]
    from PIL import Image
    results = []
    for pf in sorted(glob.glob(str(pathlib.Path(a.out_dir) / "proj_*.pt"))):
        step = re.search(r"proj_(\d+)\.pt", pf).group(1)
        lf = pathlib.Path(a.out_dir) / f"lora_{step}.pt"
        if not lf.exists():
            continue
        ps = torch.load(pf, map_location="cuda", weights_only=False)
        proj.load_state_dict(ps["projector"] if isinstance(ps, dict) and "projector" in ps else ps)
        proj.eval()
        sd = torch.load(lf, map_location="cpu", weights_only=False)
        st = sd["lora"] if isinstance(sd, dict) and "lora" in sd else sd
        miss = model.load_state_dict(st, strict=False)
        parsed = 0; scores = []
        for r in rows:
            img = Image.open(data / r["image"]).convert("RGB")
            tiles = split_image(img, a.tiles, 384)
            txt = describe(model, proj, enc, proc, tok, tokens_if := tiles,
                           "问：从这张合同页图片中抽取甲乙方名称、金额、日期、合同编号、条款号，"
                           '只输出 JSON（形如 {"parties":[],"amount":[],"dates":[],"contract_no":[],"clauses":[]}），不要解释。\n答：',
                           a.max_new)
            pred = parse_json(txt)
            if pred:
                parsed += 1
                sc = score_page(r["gold"], pred)
                if sc:
                    scores.append(sc["page_score"])
        res = {"step": int(step), "parse_rate": round(100 * parsed / len(rows), 1),
               "pages_scored": len(scores),
               "field_score": round(100 * sum(scores) / max(1, len(scores)), 1)}
        print(res, flush=True)
        results.append(res)
    best = max(results, key=lambda r: (r["field_score"], r["parse_rate"])) if results else None
    print("BEST", best, flush=True)
    pathlib.Path(a.data).parent.joinpath("doc_sweep.json").write_text(
        json.dumps({"results": results, "best": best}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
