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
import os
import json
import pathlib
import re
import sys
import time

import urllib.parse
import urllib.request

REPO = pathlib.Path(os.environ.get("REPO_ROOT") or pathlib.Path(__file__).resolve().parents[2])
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


SHOTS = [
    ("介绍一下清华大学", "清华大学位于北京，1911 年建校，前身是清华学堂；它是中国顶尖的综合性大学，工科尤其强。"),
    ("离散数学研究什么？", "离散数学研究离散结构：集合、图、逻辑、组合、数论、代数结构这些。"),
    ("他们说你答不上来。", "不知道就说不知道，我不编。"),
]


def clean_msg(msg: str, name: str = "") -> str:
    msg = re.sub(r"@\S+", "", msg)          # 去掉 @名字
    if name:
        msg = re.sub(rf"^\s*{re.escape(name)}[\s，,：:、]*", "", msg)  # 去掉句首群名片
    parts = [p.strip() for p in msg.splitlines() if p.strip()]
    out = parts[-1] if parts else msg[:300]
    return re.sub(r"^[你您][\s，,]*", "", out).strip() or out


def gen_reply_self(ev, model, tok, msg: str, max_new: int, shots: bool = True, name: str = "小深", suffix: str = "") -> str:
    q = f"{msg}\n（{suffix}）" if suffix else msg
    prompt = f"问：{q}\n答：" if not shots else "".join(
        f"问：{q}\n答：{a}\n" for q, a in SHOTS).replace("小深", name) + f"问：{q}\n答："
    try:
        out = clean(ev.gen(model, tok, prompt, max_new=max_new))
    except TypeError:
        out = clean(ev.gen(model, tok, prompt))
    if degenerate(out):
        retry = f"问：{msg}（请具体回答，不要同义反复、不要用「X是X」句式，不要编造）\n答："
        try:
            out2 = clean(ev.gen(model, tok, retry, max_new=max_new))
            if not degenerate(out2):
                out = out2
        except Exception:
            pass
    return out


def clean(out: str) -> str:
    out = (out or "").strip()
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out[:1200]


def degenerate(out: str) -> bool:
    """短到没信息、或出现 X 是 X 的复读。"""
    t = out.strip()
    if len(t) < 8:
        return True
    if re.search(r"(.{2,6})是\1", t):
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18765")
    ap.add_argument("--token", required=True)
    ap.add_argument("--room", default="play")
    ap.add_argument("--name", default=os.environ.get("BOT_NAME", "小模型"))
    ap.add_argument("--hf", help="HuggingFace 模型目录（Qwen 等会聊天的模型）")
    ap.add_argument("--ckpt", default=os.environ.get("BOT_CKPT", "/root/autodl-tmp/ckpt_100p/base100p.pt"))
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--system", default=os.environ.get("BOT_SYSTEM", "你是小Q，Qwen2.5-1.5B-Instruct，一个借住在群里的邻居家孩子，不是陈深训练的模型。说话短、真诚、有点笨拙但很愿意学；别人教你时要说谢谢。回答不超过三句。"))
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--trigger", default=os.environ.get("BOT_TRIGGER", "小模型,傻孩子,孩子,模型"))
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--after", type=int, default=0, help="从哪条消息之后开始（避免回复历史积压）")
    ap.add_argument("--state-file", default=os.environ.get("BOT_STATE", ""), help="记录已处理到哪条消息，重启后接着来")
    ap.add_argument("--no-shots", action="store_true", help="自定义 ckpt 不用少样本（野生模式）")
    ap.add_argument("--suffix", default="", help="追加在问题后的短要求，如：两句话，说完就停")
    ap.add_argument("--bot-names", default="小深,小安,小法,小S16,小野,小Q", help="这些名字视为 bot，不互相回复")
    ap.add_argument("--cooldown", type=float, default=20.0, help="两次回复最小间隔秒数")
    a = ap.parse_args()

    triggers = [t.strip() for t in a.trigger.split(",") if t.strip()]
    bot_names = {b.strip() for b in a.bot_names.split(",") if b.strip()}
    bot_names.add(a.name)
    last_reply_ts = 0.0

    def addressed(text: str, name: str) -> bool:
        # 只认「句首点名」或「@名字」，避免长文里顺带提到就全员开火
        head = text.lstrip()[:40]
        if head.startswith(name):
            return True
        if "@" + name in text:
            return True
        return False

    if a.hf:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(a.hf, trust_remote_code=True)
        _dev = "cuda" if torch.cuda.is_available() else "cpu"
        _dt = torch.bfloat16 if _dev == "cuda" else torch.float32
        hf_model = AutoModelForCausalLM.from_pretrained(a.hf, torch_dtype=_dt, trust_remote_code=True)
        hf_model.to(_dev).eval()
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
            return gen_reply_self(ev, model, tok, msg, a.max_new, shots=not a.no_shots, name=a.name, suffix=a.suffix)

    after = a.after
    if a.state_file:
        try:
            after = max(after, int(open(a.state_file, encoding="utf-8").read().strip()))
        except Exception:
            pass
        pass
    while True:
        try:
            out = call(a.url, a.token, f"/api/wait?room={a.room}&after={after}&timeout={a.interval + 20}",
                       timeout=a.interval + 30)
        except Exception as ex:
            print("[model_bot] wait err", ex, flush=True)
            time.sleep(5)
            continue
        msgs = out.get("messages", [])
        if not msgs:
            continue
        for m in msgs:
            after = max(after, m["id"])
        if a.state_file:
            try:
                open(a.state_file, "w", encoding="utf-8").write(str(after))
            except Exception:
                pass
        for m in msgs:
            text = m["text"]
            if m["sender"] in bot_names:
                continue
            if not any(addressed(text, t) for t in triggers):
                continue
            if time.time() - last_reply_ts < a.cooldown:
                continue
            print(f"[model_bot] replying to #{m['id']} {m['sender']}", flush=True)
            try:
                answer = generate(text)
                call(a.url, a.token, "/api/send", {"room": a.room, "sender": a.name, "text": answer,
                                                  "reply_to": m["id"]})
                last_reply_ts = time.time()
            except Exception as ex:
                print("[model_bot] gen err", ex, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
