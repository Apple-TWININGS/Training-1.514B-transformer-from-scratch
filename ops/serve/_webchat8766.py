# -*- coding: utf-8 -*-
"""中台对话页（8766）：加载 ctV3 单卡推理，提供极简网页 + /chat JSON 接口。"""
import importlib.util
import json
import pathlib
import sys
import threading

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

CKPT = "/root/autodl-tmp/lani_sft/sft_ct_v3.pt"
EV = "/root/repo/ops/eval/_eval610.py"

spec = importlib.util.spec_from_file_location("ev610", EV)
ev = importlib.util.module_from_spec(spec)
sys.path.insert(0, "/root/repo")
spec.loader.exec_module(ev)

from tokenizers import Tokenizer  # noqa: E402

TOK = Tokenizer.from_file(ev.TOK)
print("loading", CKPT, flush=True)
MODEL = ev.build(CKPT)
LOCK = threading.Lock()
print("model ready", flush=True)

app = FastAPI()

HTML = """<!doctype html><meta charset="utf-8"><title>Laniakea ctV3 对话</title>
<style>body{font-family:system-ui;max-width:760px;margin:24px auto;background:#0f1115;color:#e8e8ea}
#log{white-space:pre-wrap;line-height:1.6;min-height:60vh}#in{width:100%;height:70px;background:#1b1f27;color:#fff;border:1px solid #333;border-radius:8px;padding:10px}
button{margin-top:8px;padding:8px 16px;border-radius:8px;border:0;background:#3b82f6;color:#fff;cursor:pointer}
.u{color:#7dd3fc}.a{color:#e8e8ea}</style>
<div id="log"></div><textarea id="in" placeholder="输入问题，Ctrl+Enter 发送"></textarea><br><button onclick="send()">发送</button>
<script>
let msgs=[];
function add(role,text){const d=document.getElementById('log');const s=document.createElement('div');s.className=role; s.textContent=(role==='u'?'你：':'模型：')+text; d.appendChild(s); d.appendChild(document.createElement('br'));}
async function send(){const t=document.getElementById('in').value.trim(); if(!t)return; document.getElementById('in').value=''; add('u',t); msgs.push({role:'user',content:t});
 const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:msgs})}); const j=await r.json(); add('a',j.reply||j.error); msgs.push({role:'assistant',content:j.reply||''});}
document.getElementById('in').addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))send();});
</script>"""


class Msg(BaseModel):
    role: str
    content: str


class Req(BaseModel):
    messages: list[Msg]


def build_prompt(messages):
    parts = []
    for m in messages[-6:]:
        if m.role == "user":
            parts.append("问：" + m.content.strip())
        elif m.role == "assistant" and m.content.strip():
            parts.append("答：" + m.content.strip())
    parts.append("答：")
    return "\n".join(parts)


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.get("/health")
def health():
    return {"ok": True, "ckpt": CKPT}


@app.post("/chat")
def chat(req: Req):
    prompt = build_prompt(req.messages)
    with LOCK:
        try:
            text = ev.gen(MODEL, TOK, prompt, max_new=400, ban=4)
        except Exception as ex:  # noqa: BLE001
            return {"error": f"生成失败: {ex}"}
    return {"reply": (text or "").strip()}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8766, log_level="warning")
