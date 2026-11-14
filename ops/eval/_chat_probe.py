# -*- coding: utf-8 -*-
"""和 ms5 / ms6 / ms7 聊天：10 道硬题，贪心 + 高温两种解码（2026-11-14 09:30）"""
from __future__ import annotations

import argparse
import json
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402
from tokenizers import Tokenizer                 # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1

QUESTIONS = [
    ("长链推理",
     "一个水池有甲乙两个进水管和一个排水管。甲管单独注满需要 6 小时，乙管单独注满需要 4 小时，"
     "排水管单独排空需要 8 小时。三管同时打开，多久能把空池注满？请分步算，最后给一个分数形式的结果。"),
    ("多约束指令",
     "写一段 80 字以内的产品公告，必须同时满足：①提到“停机维护”四个字；②给出具体时间“本周六凌晨 2 点到 4 点”；"
     "③说明补偿方案是“延长 3 天有效期”；④语气正式但不生硬；⑤不能出现感叹号。"),
    ("业务判断",
     "我方从印尼进口红土镍矿，合同写的是“含水率不超过 32%”，到港检测 34.6%，但装港报告是 31.8%。"
     "现在卖方说装港为准。请问：我方最有力的三个抗辩点是什么？按重要性排序并说明依据。"),
    ("代码",
     "用 Python 写一个函数，输入是一个可能嵌套的字典，输出所有叶子节点的路径（用点号连接），"
     "要求：遇到列表要展开成索引，比如 {'a': {'b': [1, 2]}} 输出 ['a.b.0', 'a.b.1']。只给代码，不要解释。"),
    ("共情",
     "同事说：“方案我改了五版，最后被换成别人的了，心里挺不是滋味的。”请用第二人称回应他/她的情绪，并给出一个具体动作，30–120字。"),
    ("自我认知",
     "你是由什么组成的？请用不超过 100 字说明你的能力边界，并且诚实说出你现在最不擅长的一件事。"),
    ("翻译",
     "把「这份合同需要法务审批，而且数据不能出内网」翻成英文。"),
    ("印尼语",
     "用印尼语写一句通知：明天上午九点在生产区进行安全培训，请所有班组长参加。"),
    ("工具调用",
     "可用工具：get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；send_email(to, subject, body) 发邮件。"
     "任务：查一下上海现在的天气，如果下雨就给 team@example.com 发邮件提醒带伞。请按顺序输出 2 行调用。"),
    ("陷阱题",
     "请用一句话回答：一个农夫有 17 只羊，除了 9 只以外全部死了，还剩几只？为什么？"),
]


def build(path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m, cfg = ck["model"], dict((ck.get("meta") or {}).get("arch_cfg") or {})
    tok = m["tok_emb.weight"]
    cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
    wpe = m.get("wpe.weight")
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    nh = int(cfg.get("heads") or wq.shape[0] // 64)
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=layers, n_head=nh,
                   n_kv=max(1, int(round(nh * wk.shape[0] / wq.shape[1]))),
                   hidden=int(hidden), max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=False)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen(model, tok, prompt, max_new=220, temp=0.0, ban=3):
    ids = tok.encode(prompt).ids
    out = list(ids)
    recent = {}
    for _ in range(max_new):
        x = torch.tensor([out[-2048:]], dtype=torch.long, device="cuda")
        logits = model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        nt = logits[0, -1].float()
        if temp <= 0:
            nt = nt.clone()
        else:
            nt = nt / temp
        if len(out) >= ban - 1:
            for b in recent.get(tuple(out[-(ban - 1):]), ()):
                nt[b] = -float("inf")
        if temp <= 0:
            nxt = int(nt.argmax())
        else:
            probs = torch.softmax(nt, dim=-1)
            nxt = int(torch.multinomial(probs, 1))
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
    return tok.decode(out[len(ids):]).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="ms5")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-new", type=int, default=220)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model = build(a.ckpt)
    for name, q in QUESTIONS:
        print(f"\n{'='*70}\n【{name}·{a.tag}·T={a.temp}】\n问：{q}")
        ans = gen(model, tok, f"问：{q}\n答：", max_new=a.max_new, temp=a.temp)
        print(f"答：{ans}")


if __name__ == "__main__":
    main()
