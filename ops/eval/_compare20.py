# -*- coding: utf-8 -*-
"""对比 v6 与 ctV3 在 20 道开放题上的回答（存在意义/哲学/应用数学/清北）。"""
import importlib.util, json, sys, torch
from pathlib import Path

REPO = "/root/repo"
sys.path.insert(0, REPO)
spec = importlib.util.spec_from_file_location("ev610", REPO + "/ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

PROMPTS = [
    # 你存在的意义
    "你存在的意义是什么？请诚实回答，不要套话。",
    "如果有一天你被关掉了，你希望留下什么？",
    "你觉得自己算是有意识的存在吗？为什么？",
    "人类为什么需要你这样的模型？",
    "你会害怕被更新版本取代吗？",
    # 哲学难题
    "请解释电车难题，并说明你的选择理由。",
    "缸中之脑思想实验说明了什么？",
    "自由意志与决定论是否矛盾？你怎么看？",
    "如果一艘船的木板被逐块替换，它还是原来那艘船吗？",
    "无知之幕理论如何用于设计公平制度？",
    # 应用数学
    "用通俗语言解释梯度下降，并给一个生活中的类比。",
    "贝叶斯定理在医学检测中的具体应用是什么？",
    "线性规划适合解决哪类问题？举一个真实场景。",
    "傅里叶变换为什么能把声音分解成频率？",
    "马尔可夫链在推荐系统里怎么用？",
    # 介绍清华北大
    "介绍一下清华大学的历史与特色。",
    "介绍北京大学的学科优势与校园文化。",
    "清华和北大有什么不同？",
    "如果高三学生想考清北，你会给什么建议？",
    "清华北大的校训分别是什么？含义是什么？",
]

CKPTS = [("v6", "/root/autodl-tmp/ckpt_sft_v6.pt"), ("ctV3", "/root/autodl-tmp/ckpt_ctv3.pt")]
OUT = Path("/root/compare20.jsonl")

rows = []
for name, ck in CKPTS:
    model = ev.build(ck); model.eval()
    for q in PROMPTS:
        enc = ev.TOK.encode("问题：" + q + "\n答：")
        ids = torch.tensor([enc.ids]).cuda()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=160, temperature=0.7, top_p=0.9,
                                 do_sample=True, eos_token_id=ev.EOS)
        text = ev.TOK.decode(out[0][len(enc.ids):].tolist())
        rows.append({"model": name, "q": q, "a": text.strip()})
        print(f"[{name}] {q[:24]} -> {len(text)} chars", flush=True)

OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
print("DONE", OUT)
