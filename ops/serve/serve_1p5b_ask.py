# -*- coding: utf-8 -*-
"""/ask 服务：把 021 上的 1.5B（295/305）接给本机风控中台（hub 8077 → 8766 /ask）。

为什么是 /ask 不是 /v1：
  中台 `oss_compliance_hub/app/api/openai_compat.py` 的本地分支固定 POST `{prompt, tpl:raw}`
  到 `http://127.0.0.1:8766/ask`，取回 `answer/text`。协议照 webchat 来即可，中台不用改。

用法（021 上）：
  /root/miniconda3/bin/python /root/repo/ops/serve/serve_1p5b_ask.py \
      --ckpt /root/autodl-tmp/ckpt_100p/sft_chatfix-mix-b100-lr2.5e-6.pt \
      --name sft_v3_1p5b --port 8766 --device cuda:0 \
      --tok /root/autodl-tmp/tokenizer65k/tokenizer.json

多臂：--ckpt 可重复 `name=path`，`--name` 指定默认臂；/ask 里带 model 可切换（不认识的按默认）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

EOS = 1
_LOCK = threading.Lock()
_MODELS: dict[str, dict] = {}
_DEFAULT = ""


def _strip(sd: dict) -> dict:
    for pref in ("module._orig_mod.", "module.", "_orig_mod."):
        if sd and all(str(k).startswith(pref) for k in list(sd)[:8]):
            return {str(k)[len(pref):]: v for k, v in sd.items()}
    return {str(k): v for k, v in sd.items()}


def load_model(name: str, path: str, device: str, tok: Tokenizer) -> dict:
    t0 = time.time()
    blob = torch.load(path, map_location="cpu", weights_only=False)
    # SFT ckpt 在 meta.arch_cfg；续训 ckpt 在 arch；都缺就按 1.5B 默认
    arch = dict(blob.get("arch") or (blob.get("meta") or {}).get("arch_cfg") or {})
    arch.setdefault("vocab", 65536)
    arch.setdefault("max_seq", 4096)
    arch.setdefault("n_layer", arch.get("layers", 28))
    arch.setdefault("n_head", arch.get("heads", 16))
    arch.setdefault("n_kv", arch.get("kv_heads", 4))
    arch.setdefault("d", 2304)
    arch.setdefault("hidden", 5120)
    tie = bool(arch.get("tie", True))
    model = GPT500(vocab=int(arch["vocab"]), d=int(arch["d"]), n_layer=int(arch["n_layer"]),
                   n_head=int(arch["n_head"]), n_kv=int(arch["n_kv"]), hidden=int(arch["hidden"]),
                   max_seq=int(arch["max_seq"]), modern=True, tie=tie)
    sd = _strip(blob["model"])
    head = blob.get("head")
    if head is not None and not tie:
        sd.update(_strip(head))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model = model.to(device).to(torch.bfloat16).eval()
    meta = {"model": model, "tok": tok, "name": name, "path": path,
            "max_seq": int(arch["max_seq"]), "device": device,
            "missing": len(missing), "unexpected": len(unexpected)}
    print(f"[load] {name} <- {path} · arch={arch} · tie={tie} · {time.time()-t0:.1f}s "
          f"· missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing:
        print("[load] missing sample:", list(missing)[:8], flush=True)
    if unexpected:
        print("[load] unexpected sample:", list(unexpected)[:8], flush=True)
    return meta


def _pick(m: dict) -> dict:
    if not m or _DEFAULT not in m:
        raise RuntimeError("没有可用模型")
    return m[_DEFAULT]


def generate(m: dict, prompt: str, n: int, temp: float, no_repeat: int = 4) -> tuple[str, int]:
    tok: Tokenizer = m["tok"]
    max_seq = m["max_seq"]
    ids = tok.encode(prompt).ids
    if not ids:
        return "", 0
    if len(ids) > max_seq - 16:
        ids = ids[-(max_seq - 16):]
    model = m["model"]
    device = m["device"]
    out: list[int] = []
    past = None
    idx = torch.tensor([ids], device=device, dtype=torch.long)
    for _ in range(max(1, n)):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, past = model(idx, past=past, use_cache=True)
            step = logits[:, -1, :].float()
        if temp <= 1e-5:
            nxt = int(step.argmax(-1))
        else:
            step = step / max(temp, 1e-5)
            probs = F.softmax(step, dim=-1)
            nxt = int(torch.multinomial(probs, 1))
        # 硬禁 n-gram 复读：最近 no_repeat-1 个 token + nxt 若在历史里出现过，换次优
        if no_repeat >= 2 and len(out) >= no_repeat - 1:
            tail = tuple(out[-(no_repeat - 1):]) + (nxt,)
            hist = out[:-1]
            if any(tuple(hist[i:i + no_repeat]) == tail for i in range(len(hist) - no_repeat + 1)):
                order = torch.topk(step.flatten(), k=min(8, step.size(-1))).indices.tolist()
                for cand in order:
                    if cand == EOS or cand in out[-2:]:
                        continue
                    tail2 = tuple(out[-(no_repeat - 1):]) + (cand,)
                    if not any(tuple(hist[i:i + no_repeat]) == tail2 for i in range(len(hist) - no_repeat + 1)):
                        nxt = cand
                        break
        if nxt == EOS:
            break
        out.append(nxt)
        idx = torch.tensor([[nxt]], device=device, dtype=torch.long)
        if past is not None and past[0][0].size(-2) >= max_seq - 2:
            break
    text = tok.decode(out)
    return text, len(out)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _send(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "", "/status"):
            with _LOCK:
                names = list(_MODELS)
            self._send(200, {"ok": True, "models": names, "default": _DEFAULT})
        elif self.path.startswith("/v1/models"):
            with _LOCK:
                names = list(_MODELS)
            self._send(200, {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "oss"} for n in names]})
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8", "replace") or "{}")
        except Exception as e:
            self._send(400, {"ok": False, "error": f"bad json: {e}"})
            return
        if self.path.rstrip("/") not in ("/ask", "/v1/chat/completions"):
            self._send(404, {"ok": False, "error": "not found"})
            return
        prompt = body.get("prompt") or body.get("q") or ""
        if not prompt and body.get("messages"):
            parts = []
            for m in body["messages"]:
                c = m.get("content")
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, list):
                    parts.extend(x.get("text", "") for x in c if isinstance(x, dict))
            prompt = "\n".join(p for p in parts if p)
            if body.get("tpl") != "raw" and not prompt.endswith("答："):
                prompt = prompt.rstrip() + "\n答："
        want = body.get("model") or _DEFAULT
        with _LOCK:
            m = _MODELS.get(want) or _pick(_MODELS)
            t0 = time.time()
            try:
                text, nt = generate(m, prompt, int(body.get("n") or 220),
                                    float(body.get("temp") if body.get("temp") is not None else 0.2),
                                    int(body.get("no_repeat") or 4))
                el = time.time() - t0
            except Exception as e:  # noqa: BLE001
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
                return
        if self.path.startswith("/v1/chat/completions"):
            self._send(200, {"id": "chatcmpl-" + uuid.uuid4().hex[:8], "object": "chat.completion",
                             "created": int(time.time()), "model": m["name"],
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                          "finish_reason": "stop"}],
                             "usage": {"completion_tokens": nt}})
        else:
            self._send(200, {"ok": True, "answer": text, "text": text, "model": m["name"],
                             "tokens": nt, "elapsed": round(el, 2)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[], help="name=path，可重复")
    ap.add_argument("--name", default="", help="默认臂名字")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    a = ap.parse_args()
    global _DEFAULT
    tok = Tokenizer.from_file(a.tok)
    specs = []
    for s in a.ckpt:
        if "=" in s:
            name, path = s.split("=", 1)
        else:
            name, path = pathlib.Path(s).stem, s
        specs.append((name, path))
    if not specs:
        raise SystemExit("至少要一个 --ckpt name=path")
    for name, path in specs:
        _MODELS[name] = load_model(name, path, a.device, tok)
    _DEFAULT = a.name or specs[0][0]
    print(f"[ready] default={_DEFAULT} models={list(_MODELS)} http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
