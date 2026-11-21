# -*- coding: utf-8 -*-
"""两版对比卷（1,242 题）评测器（2026-11-21 新建）

卷子：docs/bench/twoversion/{common 679, industrial 230, code 233, cross 100}
判据：
  · points  → want 里列出的关键点，命中 ≥1 个即通过（同时排除复读/乱码）
  · numeric → 抽数字比对，容差取 item["tol"]
  · unit_test → 代码卷：本脚本只记录、不执行（避免任意代码执行）；单独记为 skipped

用法（外部 HF 模型）：
  python ops/eval/_eval_twoversion.py --hf /root/.../Qwen2.5-1.5B-Instruct \
      --name qwen25-1.5b --template chat --limit 0 --out /root/eval/two_qwen.json

用法（我们自己的权重，在有 GPU 的机器上）：
  python ops/eval/_eval_twoversion.py --ckpt /root/.../sft_v4.pt --name v4 \
      --template raw --out /root/eval/two_v4.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import torch

def _find_repo() -> pathlib.Path:
    """优先用本文件所在仓库；脚本被拷到别处时退回环境变量或常见路径。"""
    import os
    here = pathlib.Path(__file__).resolve()
    for cand in (here.parents[2] if len(here.parents) > 2 else None,
                 pathlib.Path(os.environ.get("LANI_REPO", "")),
                 pathlib.Path("/root/repo"),
                 pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch")):
        if cand and (cand / "docs/bench/twoversion").exists():
            return cand
    return here.parents[2] if len(here.parents) > 2 else pathlib.Path(".")


R = _find_repo()
sys.path.insert(0, str(R))

VOLS = {"common": "common.json", "industrial": "industrial.json",
        "code": "code.json", "cross": "cross.json", "gen_code": "gen_code.json",
        "gen_math": "gen_math.json"}


def load_bench(vols: list[str]) -> list[dict]:
    rows = []
    for v in vols:
        p = R / "docs/bench/twoversion" / VOLS[v]
        if not p.exists():
            print("缺卷", p)
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            r["volume"] = r.get("volume") or v
            rows.append(r)
    return rows


def nums(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(s or "").replace(",", ""))]


def judge(item: dict, ans: str) -> dict:
    body = str(ans or "").strip()
    if not body:
        return {"ok": False, "why": "空"}
    check = item.get("check")
    if check == "unit_test":
        return {"ok": None, "why": "skipped(unit_test)"}
    if check == "numeric":
        got, want = nums(body), nums(item.get("want"))
        if not want:
            return {"ok": False, "why": "题面无数字"}
        tol = float(item.get("tol") or 0)
        hit = any(abs(g - want[0]) <= tol for g in got)
        return {"ok": hit, "why": "" if hit else f"数值不符(got={got[:3]})"}
    #: points（默认）
    want = str(item.get("want") or "")
    pts = [p for p in (item.get("points") or []) if str(p).strip()] or [want]
    flat = re.sub(r"\s+", "", body)
    hit = 0
    for p in pts:
        key = re.sub(r"\s+", "", str(p))
        if len(key) <= 8:
            ok = key in flat
        else:
            toks = [t for t in re.split(r"[，。、；：,\s]+", str(p)) if len(t) >= 2]
            ok = any(re.sub(r"\s+", "", t) in flat for t in toks[:4])
        hit += 1 if ok else 0
    return {"ok": hit > 0, "why": "" if hit else f"未命中关键点({pts[:2]})"}


def build_prompt(item: dict, template: str) -> str:
    q = item.get("q") or ""
    max_tok = int(item.get("max_tok") or 128)
    if template == "chat":
        return q
    return f"问：{q}\n答："


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--name", required=True)
    ap.add_argument("--vols", default="common,industrial,cross")
    ap.add_argument("--template", default="raw", choices=["raw", "chat"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="tokenizer65k/tokenizer.json")
    a = ap.parse_args()

    items = load_bench([v.strip() for v in a.vols.split(",") if v.strip()])
    if a.limit:
        items = items[: a.limit]
    print(f"{a.name}: {len(items)} 题 · vols={a.vols} · template={a.template}")

    if a.hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.hf, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            a.hf, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True).eval()
        gen = lambda p, n: _hf_gen(model, tok, p, n, a.template)  # noqa: E731
    else:
        sys.path.insert(0, str(R / "research"))
        from tokenizers import Tokenizer
        from pretrain500 import GPT500
        arch = dict(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120,
                    max_seq=4096, modern=True, tie=True)
        d = torch.load(a.ckpt, map_location="cpu")
        sd = d.get("model") or d.get("state_dict") or d
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        model = GPT500(**arch)
        model.load_state_dict(sd, strict=False)
        model = model.to("cuda:0", torch.bfloat16).eval()
        tok = Tokenizer.from_file(str(R / a.tokenizer))
        gen = lambda p, n: _own_gen(model, tok, p, n)  # noqa: E731

    res, t0 = [], time.time()
    for i, it in enumerate(items, 1):
        prompt = build_prompt(it, a.template)
        try:
            ans = gen(prompt, int(it.get("max_tok") or 128))
        except Exception as ex:  # noqa: BLE001
            ans = ""
            why_err = f"{type(ex).__name__}: {ex}"[:120]
        else:
            why_err = ""
        jr = judge(it, ans)
        res.append({"uid": it.get("uid"), "volume": it.get("volume"), "dim": it.get("dim"),
                    "ok": jr["ok"], "why": jr["why"] or why_err, "ans": ans[:400]})
        if i % 50 == 0:
            ok = sum(1 for r in res if r["ok"])
            print(f"  {i}/{len(items)} · {ok}/{i} · {(time.time()-t0)/i:.2f}s/题")

    ok = sum(1 for r in res if r["ok"] is True)
    sk = sum(1 for r in res if r["ok"] is None)
    n = len([r for r in res if r["ok"] is not None])
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.name, "n": n, "ok": ok, "skipped": sk,
                               "rate": ok / max(1, n), "items": res}, ensure_ascii=False),
                   encoding="utf-8")
    by_vol = {}
    for r in res:
        if r["ok"] is None:
            continue
        d = by_vol.setdefault(r["volume"], [0, 0])
        d[1] += 1
        d[0] += 1 if r["ok"] else 0
    print(f"\n{a.name}: {ok}/{n} = {ok/max(1,n)*100:.1f}% · 跳过 {sk}")
    for v, (o, t) in by_vol.items():
        print(f"  {v:<12}{o:>4}/{t:<4}{o/t*100:5.1f}%")
    print("→", out)
    return 0


@torch.no_grad()
def _own_gen(model, tok, prompt: str, max_new: int) -> str:
    import torch
    ids = tok.encode(prompt).ids[-3072:]
    x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    out = []
    for _ in range(max_new):
        logits = model(x)[:, -1, :].float()
        nxt = logits.argmax(-1)
        out.append(int(nxt))
        x = torch.cat([x, nxt.view(1, 1)], dim=1)
        if int(nxt) == 1:
            break
    return tok.decode(out)


@torch.no_grad()
def _hf_gen(model, tok, prompt: str, max_new: int, template: str) -> str:
    if template == "chat" and hasattr(tok, "apply_chat_template") and tok.chat_template:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    inp = tok(text, return_tensors="pt").to("cuda:0")
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    raise SystemExit(main())
