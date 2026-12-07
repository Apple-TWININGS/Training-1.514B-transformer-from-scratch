# -*- coding: utf-8 -*-
"""P1 doc/contract field-extraction eval for the vision arm (proj [+LoRA] + 1.5B text backbone).

Runs on a GPU host. Example:
  python ops/vlm/_doc_eval.py --ckpt /root/autodl-tmp/ckpt_100p/base100p.pt \
    --proj /root/autodl-tmp/vlm_data/projector_vsft_1126.pt \
    --lora /root/autodl-tmp/vlm_data/lora_vsft_1126.pt \
    --data /root/autodl-tmp/contract_eval --tiles 4 --out /root/autodl-tmp/eval/doc_p1.json
"""
from __future__ import annotations

import argparse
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
PROMPT = (
    "你是合同信息抽取工具。请从这张合同页图片中抽取字段，输出 JSON："
    '{"parties": ["甲方/乙方名称"], "amount": ["金额"], "dates": ["日期"], '
    '"contract_no": ["合同编号"], "clauses": ["条款号"]}。只输出 JSON，不要解释。'
)
_recent = {}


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
def describe_multi(model, proj, enc, proc, tok, tiles, prompt, max_new=256):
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


def norm(s: str) -> str:
    s = str(s).lower()
    return re.sub(r"[\s\u3000,，.。:：;；()（）【】\[\]“”\"'、/\\\-_]", "", s)


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def score_page(gold: dict, pred: dict):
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
    return {"fields": fields,
            "page_score": sum(1 for v in fields.values() if v["ok"]) / len(fields)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--proj", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--tile-size", type=int, default=384)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model, cfg = load_backbone(a.ckpt, "cuda", torch.bfloat16)
    inject(model)
    model = model.to("cuda", dtype=torch.bfloat16).eval()
    if a.lora:
        sd = torch.load(a.lora, map_location="cpu", weights_only=False)
        st = sd["lora"] if isinstance(sd, dict) and "lora" in sd else sd
        miss = model.load_state_dict(st, strict=False)
        print("LoRA missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
    enc = SiglipModel.from_pretrained(SIGLIP, torch_dtype=torch.bfloat16).to("cuda").eval()
    proc = AutoImageProcessor.from_pretrained(SIGLIP)
    proj = VisionProjector(in_dim=enc.config.vision_config.hidden_size, hidden=4096,
                           out_dim=cfg["d"], depth=2).to("cuda").to(torch.bfloat16)
    ps = torch.load(a.proj, map_location="cuda", weights_only=False)
    proj.load_state_dict(ps["projector"] if isinstance(ps, dict) and "projector" in ps else ps)
    proj.eval()

    from PIL import Image
    data = pathlib.Path(a.data)
    rows = [json.loads(l) for l in open(data / "gold.jsonl", encoding="utf-8")]
    results, parsed = [], 0
    agg = {}
    for i, r in enumerate(rows, 1):
        img = Image.open(data / r["image"]).convert("RGB")
        tiles = split_image(img, a.tiles, a.tile_size) if a.tiles > 1 else [img]
        text = describe_multi(model, proj, enc, proc, tok, tiles, PROMPT, a.max_new)
        pred = parse_json(text)
        sc = score_page(r["gold"], pred) if pred else None
        if pred is not None:
            parsed += 1
        if sc:
            for f, v in sc["fields"].items():
                d = agg.setdefault(f, {"pages": 0, "ok": 0})
                d["pages"] += 1
                d["ok"] += int(v["ok"])
        results.append({"image": r["image"], "doc_id": r.get("doc_id"), "lang": r["gold"].get("lang"),
                        "pred": pred, "raw": text[:800], "score": sc})
        print(i, "/", len(rows), r["image"], "parsed" if pred else "NO_JSON", flush=True)

    summary = {
        "n_pages": len(rows),
        "json_parse_rate": round(100 * parsed / max(1, len(rows)), 1),
        "fields": {f: {"pages": v["pages"], "ok": v["ok"],
                       "acc": round(100 * v["ok"] / v["pages"], 1)} for f, v in agg.items()},
    }
    page_scores = [r["score"]["page_score"] for r in results if r["score"]]
    summary["page_field_score"] = round(100 * sum(page_scores) / max(1, len(page_scores)), 1)
    out = {"ckpt": a.ckpt, "proj": a.proj, "lora": a.lora, "tiles": a.tiles,
           "summary": summary, "rows": results}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
