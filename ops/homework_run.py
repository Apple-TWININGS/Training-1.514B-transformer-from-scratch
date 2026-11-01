# -*- coding: utf-8 -*-
"""跑「交作业」任务：让模型交文件，我们存盘 + 后面真的去执行/检查。

用法（GPU 机）：
    python ops/homework_run.py --ckpt /root/.../M500L_S11.pt --tag M500L_S11 \
        --bench docs/bench/homework_tasks.json --outdir /root/autodl-tmp/_lesson9/hw
    python ops/homework_run.py --hf /root/_hf_models/qwen08base --tag qwen08base ...
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))


def load_ours(ckpt: str):
    import torch
    from research.pretrain500 import GPT500
    from research import tok65k
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ac = ck["meta"]["arch_cfg"]
    wpe = (ck.get("model") or {}).get("wpe.weight")
    max_pos = int(wpe.shape[0]) if wpe is not None else 4096
    m = GPT500(vocab=ac["vocab"], d=ac["d"], n_layer=ac["layers"], n_head=ac["heads"],
               n_kv=ac["kv_heads"], hidden=ac["hidden"], max_seq=max_pos,
               modern=(ck["meta"]["arch"] != "legacy"), tie=ac["tie"])
    m.load_state_dict(ck["model"], strict=False)
    m.eval()
    b = tok65k.load(ck["tokenizer"] if isinstance(ck.get("tokenizer"), str) else None,
                    eos_id=int((ck["meta"].get("posttrain") or {}).get("eos_id") or 1))
    return m, b


def gen_ours(model, bundle, prompt: str, n: int, device: str) -> str:
    import torch
    ids = bundle.encode(prompt)
    with torch.no_grad():
        for _ in range(n):
            out = model(torch.tensor([ids], device=device))
            out = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
            nxt = int(out.argmax(-1))
            if nxt == bundle.eos_id:
                break
            ids.append(nxt)
    return bundle.decode(ids[len(bundle.encode(prompt)):])


def gen_hf(model, tok, prompt: str, n: int, device: str) -> str:
    import torch
    try:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    except Exception:                                   # noqa: BLE001
        text = prompt
    inp = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=n, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="docs/bench/homework_tasks.json")
    ap.add_argument("--ckpt")
    ap.add_argument("--hf")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n", type=int, default=640)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    tasks = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    if a.ckpt:
        model, bundle = load_ours(a.ckpt)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        bundle = AutoTokenizer.from_pretrained(a.hf, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(a.hf, torch_dtype="auto",
                                                    trust_remote_code=True)
    model.to(a.device)
    d = pathlib.Path(a.outdir) / a.tag
    d.mkdir(parents=True, exist_ok=True)

    meta = []
    for t in tasks:
        prompt = f"问：{t['prompt']}\n答：" if a.ckpt else t["prompt"]
        t0 = time.time()
        try:
            text = (gen_ours(model, bundle, prompt, a.n, a.device) if a.ckpt
                    else gen_hf(model, bundle, prompt, a.n, a.device))
        except Exception as exc:                        # noqa: BLE001
            text = f"(生成失败 {type(exc).__name__})"
        (d / t["file"]).write_text(text, encoding="utf-8")
        meta.append({"id": t["id"], "file": t["file"], "chars": len(text),
                     "secs": round(time.time() - t0, 1)})
        print(f"  {t['id']} → {t['file']} · {len(text)} 字 · {time.time()-t0:.1f}s", flush=True)
    (d / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.tag} 完成 → {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
