# -*- coding: utf-8 -*-
"""把 1.5B 小模型接进群聊（"傻孩子"成员）。

运行位置：必须在有 GPU 且能访问 chatroom 服务端的那台机器上跑（如 019/002），
例如（server 在 019 本机时）：

    python ops/chatroom/model_bot.py --url http://127.0.0.1:18765 --token <token> \
        --room play --name 小模型 --ckpt /root/autodl-tmp/ckpt_100p/base100p.pt \
        --tokenizer /root/autodl-tmp/tokenizer65k/tokenizer.json --max-new 160

行为：等待 #play 里的新消息 → 若消息 @它 或提到关键词（小模型/傻孩子/孩子）→ 用模型生成回复 → 发到群里。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import sys
import time

import urllib.parse
import urllib.request

REPO = pathlib.Path("/root/repo")
EVAL = REPO / "ops/eval/_eval610.py"


def load_eval_module():
    spec = importlib.util.spec_from_file_location("ev", str(EVAL))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO))
    spec.loader.exec_module(mod)
    return mod


def call(url: str, token: str, path: str, payload: dict | None = None, timeout: float = 60.0):
    full = url.rstrip("/") + path
    full = full + ("&" if "?" in full else "?") + "token=" + urllib.parse.quote(token)
    data = None
    headers = {"X-Token": token}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(full, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def gen_reply_self(ev, model, tok, msg: str, max_new: int) -> str:
    prompt = f"问：{msg}\n答："
    try:
        out = ev.gen(model, tok, prompt, max_new=max_new)
    except TypeError:
        out = ev.gen(model, tok, prompt)
    return clean(out)


def clean(out: str) -> str:
    out = (out or "").strip()
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out[:1200]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18765")
    ap.add_argument("--token", required=True)
    ap.add_argument("--room", default="play")
    ap.add_argument("--name", default="小模型")
    ap.add_argument("--hf", help="HuggingFace 模型目录（Qwen 等会聊天的模型）")
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_100p/base100p.pt")
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--system", default="你是小Q，Qwen2.5-1.5B-Instruct，一个借住在群里的邻居家孩子，不是陈深训练的模型。说话短、真诚、有点笨拙但很愿意学；别人教你时要说谢谢。回答不超过三句。")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--trigger", default="小模型,傻孩子,孩子,模型")
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--after", type=int, default=0, help="从哪条消息之后开始（避免回复历史积压）")
    a = ap.parse_args()

    triggers = [t.strip() for t in a.trigger.split(",") if t.strip()]
    if a.hf:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(a.hf)
        hf_model = AutoModelForCausalLM.from_pretrained(a.hf, torch_dtype=torch.bfloat16, device_map="cuda")
        hf_model.eval()
        print(f"[model_bot] loaded HF {a.hf} as {a.name}", flush=True)

        def generate(msg: str) -> str:
            msgs = [{"role": "system", "content": a.system}, {"role": "user", "content": msg}]
            prompt = hf_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = hf_tok(prompt, return_tensors="pt").to(hf_model.device)
            with torch.no_grad():
                ids = hf_model.generate(**inputs, max_new_tokens=a.max_new, do_sample=True,
                                        temperature=a.temperature, top_p=0.9,
                                        repetition_penalty=1.1, pad_token_id=hf_tok.eos_token_id)
            out = hf_tok.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            return clean(out)
    else:
        ev = load_eval_module()
        model = ev.build(a.ckpt)
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        print(f"[model_bot] loaded {a.ckpt} as {a.name}", flush=True)

        def generate(msg: str) -> str:
            return gen_reply_self(ev, model, tok, msg, a.max_new)

    after = a.after
    while True:
        try:
            out = call(a.url, a.token, f"/api/wait?room={a.room}&after={after}&timeout={a.interval + 20}",
                       timeout=a.interval + 30)
        except Exception as ex:
            print("[model_bot] wait err", ex, flush=True)
            time.sleep(5)
            continue
        for m in out.get("messages", []):
            after = max(after, m["id"])
            text = m["text"]
            if m["sender"] == a.name:
                continue
            if not any(t in text for t in triggers):
                continue
            print(f"[model_bot] replying to #{m['id']} {m['sender']}", flush=True)
            try:
                answer = generate(text)
                call(a.url, a.token, "/api/send", {"room": a.room, "sender": a.name, "text": answer,
                                                  "reply_to": m["id"]})
            except Exception as ex:
                print("[model_bot] gen err", ex, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
