# -*- coding: utf-8 -*-
"""Laniakea-1.5B 本地推理服务（纯 PyTorch，CPU / CUDA / Apple MPS 都能跑）（2026-11-21）

不需要 llama.cpp、不需要 GGUF：
  pip install torch tokenizers fastapi uvicorn
  python ops/serve/serve_cpu.py --ckpt Laniakea-1.5B-v2.pt --port 8770

然后在任何 OpenAI 客户端里把 base_url 指向 http://127.0.0.1:8770/v1

速度参考（1.5B，fp32 → 建议 --bf16）：
  · M4 Mac mini（16GB）：约 25–40 tok/s
  · RTX 4060 笔记本：约 80–120 tok/s
  · 纯 CPU（8 核）：约 6–12 tok/s
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research.pretrain500 import GPT500  # noqa: E402

ARCH = dict(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120,
            max_seq=4096, modern=True, tie=True)


def pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(ckpt: str, dev: torch.device, dtype: torch.dtype) -> GPT500:
    d = torch.load(ckpt, map_location="cpu")
    sd = d.get("model") or d.get("state_dict") or d
    head = d.get("head")
    if head is not None and "head.weight" not in sd:
        sd["head.weight"] = head
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model = GPT500(**ARCH)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"装权重：缺失 {len(missing)} · 多余 {len(unexpected)}")
    return model.to(dev, dtype=dtype).eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer65k/tokenizer.json")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--no-server", action="store_true", help="只做一次冒烟生成，方便先验证")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    dev = pick_device(a.device)
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[a.dtype]
    model = load(a.ckpt, dev, dt)

    @torch.no_grad()
    def generate(prompt: str, max_new: int = 256, temp: float = 0.7, top_p: float = 0.9) -> str:
        ids = tok.encode(prompt).ids[-ARCH["max_seq"] + max_new:]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        out = []
        t0 = time.time()
        for _ in range(max_new):
            logits = model(x)[:, -1, :].float()
            if temp <= 0:
                nxt = logits.argmax(-1)
            else:
                logits = logits / temp
                probs = torch.softmax(logits, -1)
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, -1)
                sp[..., cum - sp > top_p] = 0
                sp = sp / sp.sum(-1, keepdim=True)
                nxt = torch.multinomial(sp, 1).squeeze(0)
            out.append(int(nxt))
            x = torch.cat([x, nxt.view(1, 1)], dim=1)
            if int(nxt) == 2:  # eos
                break
        txt = tok.decode(out)
        print(f"[{time.time()-t0:.1f}s · {len(out)} tok · "
              f"{len(out)/max(0.01, time.time()-t0):.1f} tok/s]")
        return txt

    if a.no_server:
        print(generate("问：OSS 是什么公司？\n答：", max_new=120))
        return 0

    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    app = FastAPI()

    class Msg(BaseModel):
        role: str = "user"
        content: str = ""

    class Req(BaseModel):
        model: str = "laniakea"
        messages: list[Msg] = []
        max_tokens: int = 256
        temperature: float = 0.7
        top_p: float = 0.9

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": "laniakea-1.5b", "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat(r: Req):
        prompt = "".join(f"{m.role}: {m.content}\n" for m in r.messages) + "assistant: "
        txt = generate(prompt, r.max_tokens, r.temperature, r.top_p)
        return {
            "id": "chatcmpl-local", "object": "chat.completion", "model": r.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": txt},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    @app.get("/health")
    def health():
        return {"ok": True, "device": str(dev), "dtype": a.dtype}

    uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    raise SystemExit(main())
