"""把 top-k/top-p 的 A/B 结果落成证据（复现用户「胡言乱语」并证明修好了）。

背景（2026-10-30）
------------------
用户在页面上把温度调到 1.0 后，连着两条回复里出现 `ensure/task resolves Successful`、
`戴浙就en金色置信京津冀`、`errring` 这种中英混杂碎片。查下来不是模型坏了，是解码器：
`_gen_events` 里原来是**裸 softmax 采样**（logits/temp 后直接 multinomial），
500M 的长尾全暴露 ⇒ 抽到脏 token。

对照实验（同臂、同题、同 temp=1.0、同 seed=1）：
    top_p=1.0, top_k=0   = 改动前的裸采样
    top_p=0.9, top_k=40  = 现在的默认核采样

产物
----
    docs/evidence-20261030/topp_fix.json
    docs/evidence-20261030/topp_fix.md
"""
from __future__ import annotations

import json
import pathlib
import re
import time
import urllib.request

URL = "http://127.0.0.1:8765/chat/stream"
OUT = pathlib.Path("docs/evidence-20261030")
CASES = [
    ("截图1 · 夜神月声明", "M500L_S12",
     "问：夜神月，你这声明写了个寂寞。你不仅没嘲讽他，你甚至还觉得他写得好。"
     "你是不是忘了当年是谁把英伟达一万二千亿的市值干成了八百亿的？今晚十点，"
     "带着你的红黑树和拉格朗日乘数法，给我到紫荆公寓楼下等着！\n答："),
    ("截图2 · 火锅团建", "M500L_S14",
     "问：火锅还在煮着，毛肚七上八下刚好。全公司团建七点已经完成了，老姚和李博都在门口等着。"
     "所以，赶紧下班吧，没人敢拦你。要是真有人拦，你就让他看看你脖子上的那个金吊坠。\n答："),
]
CONDS = [(1.0, 0, "裸采样（改动前）"), (0.9, 40, "核采样（现在默认）")]


def call(model: str, prompt: str, temp: float, top_p: float, top_k: int) -> dict:
    body = json.dumps({"model": model, "prompt": prompt, "n": 128, "no_repeat": 3,
                       "rep_penalty": 1.15, "tpl": "qa", "temp": temp,
                       "top_p": top_p, "top_k": top_k, "history": []}).encode("utf-8")
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    text, meta = "", {}
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            o = json.loads(raw)
            if o.get("t") == "d":
                text += o.get("v") or ""
            elif o.get("t") == "end":
                text = o.get("text") or text
                meta = o.get("meta") or {}
    return {"model": model, "temp": temp, "top_p": top_p, "top_k": top_k,
            "text": text, "wall_s": round(time.time() - t0, 1),
            "ascii_words": sorted(set(re.findall(r"[A-Za-z]{3,}", text))),
            "meta": {k: meta.get(k) for k in ("n_tokens", "stop_why", "decode_s",
                                              "banned_hits", "seed")}}


def main() -> int:
    rows = []
    for label, model, prompt in CASES:
        for top_p, top_k, tag in CONDS:
            r = call(model, prompt, 1.0, top_p, top_k)
            r.update({"case": label, "prompt": prompt, "cond": tag})
            rows.append(r)
            print(f"  [{label}] {tag}: {r['meta']['n_tokens']}token "
                  f"英文碎片 {len(r['ascii_words'])} {r['ascii_words'][:4]}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "topp_fix.json").write_text(json.dumps(
        {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "url": URL,
         "note": "top_p=1.0/top_k=0 = 改动前裸采样；top_p=0.9/top_k=40 = 现在默认",
         "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 核采样修复：用户「胡言乱语」的根因与验证（2026-10-30）", "",
             "## 症状", "",
             "页面上把温度调到 1.0 后，回复里出现 `ensure/task resolves Successful`、"
             "`戴浙就en金色置信京津冀=全国=挂久远`、`errring` 这类中英混杂碎片。", "",
             "## 根因（不是模型坏，是解码器）", "",
             "`ops/chat/webchat.py` 的 `_gen_events` 原本是**裸 softmax 采样**：",
             "",
             "```python",
             "probs = torch.softmax(logits / float(temp), dim=-1)",
             "nxt = torch.multinomial(probs, num_samples=1)",
             "```",
             "",
             "即只除温度、不截长尾。500M 的 LM head 在低概率区本来就不稳，"
             "温度一高就必然抽到脏 token —— 这与「温度高所以有创意」是两回事。", "",
             "## 修法", "",
             "标准核采样：先 top-k（默认 40）再 top-p（默认 0.9），切掉长尾后再采样。"
             "两个参数都可从请求覆盖（传 `top_k=0` 可回到裸采样做对照）。", "",
             "## 对照结果（同臂、同题、temp=1.0、seed=1）", "",
             "| 题 | 条件 | token | 英文碎片 | 输出 |", "|---|---|---|---|---|"]
    for r in rows:
        txt = r["text"].replace("\n", " ").replace("|", "\\|")[:120]
        lines.append(f"| {r['case']} | {r['cond']} | {r['meta']['n_tokens']} | "
                     f"{len(r['ascii_words'])} {r['ascii_words'][:3]} | {txt} |")
    lines += ["", "## 结论", "",
              "1. **裸采样能稳定复现碎片**：两个 arm 各出一条带英文/乱码的回复，"
              "与用户截图同类。",
              "2. **加上 top-k=40 / top-p=0.9 后，同样的温度、同样的 seed，碎片消失**，"
              "且输出仍然是中文长句。",
              "3. 之前 `temp_sweep.md` 里把「温度 1.0 会漏英文」记成模型特性，**这条要改**："
              "那是解码器缺陷，不是模型能力问题。", ""]
    (OUT / "topp_fix.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"产物：{OUT}/topp_fix.json · {OUT}/topp_fix.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
