#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""把脱敏后的制度文本转成**长答案**问答（SFT 专用，不外发）。

用户 2026-11-01：「答案尽量长一点 把几个点合并 不然怕模型学的又很短」+「脱敏 去掉人名」。

做法
----
1. 读 `E:\\_oss_rules_txt\\*.txt`（已清洗脱敏）
2. 按「第X章/第X条」切块，每块 800–2,500 字
3. DeepSeek 生成问答：**答案 300–800 字、合并 3–5 个要点、连续叙述不分点、引用条款号**
4. 二次脱敏（防模型把残留姓名编回去）+ 长度闸（<250 字丢弃）
"""
from __future__ import annotations
import os

import json
import pathlib
import re
import time
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
SRC = pathlib.Path(r"E:\_oss_rules_txt")
OUT = pathlib.Path("docs/sft/buckets_final4/sft_internal_qa.jsonl")
LOG = pathlib.Path("docs/sft/_internal_qa_log.json")
PHONE = re.compile(r"1[3-9]\d{9}")
NAME_AFTER = re.compile(r"(姓名|签[字章]|经办人|负责人|联系人|申请人|审批人)[：:\s]*([\u4e00-\u9fff]{2,4})")


def call(prompt: str, retries: int = 3) -> str:
    body = json.dumps({"model": "deepseek-chat",
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.7, "max_tokens": 2200}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())["choices"][0]["message"].get("content") or ""
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                return ""
            time.sleep(3)
    return ""


def scrub(t: str) -> str:
    t = NAME_AFTER.sub(lambda m: f"{m.group(1)}：某人", t)
    t = PHONE.sub("【手机号】", t)
    return t


def chunks(body: str, size: int = 2000) -> list[str]:
    paras = [p for p in body.split("\n") if len(p.strip()) > 20]
    out, buf = [], ""
    for p in paras:
        if len(buf) + len(p) > size and len(buf) > 600:
            out.append(buf)
            buf = p
        else:
            buf += "\n" + p
    if len(buf) > 600:
        out.append(buf)
    return out


def main() -> int:
    files = sorted(SRC.glob("*.txt"))
    rows, log = [], []
    for f in files:
        body = f.read_text(encoding="utf-8", errors="ignore")
        title = f.stem
        for k, piece in enumerate(chunks(body)):
            prompt = (
                f"下面是一份公司制度的节选（已脱敏，人名用「某人」代替）。"
                f"请生成一个【问答对】，用于训练公司内部知识助手。\n\n"
                f"制度名：{title}\n节选：\n{piece}\n\n"
                "硬要求：\n"
                "1. 问句要具体（例如「XX 制度里，采购金额多少需要招标？」），不要问「制度讲了什么」；\n"
                "2. **答案 300–800 字**，把 3–5 个相关要点**合并成一段连续叙述**，不要分点罗列、不要只答一句；\n"
                "3. 必须引用条款号（如「依据第 12 条」）；\n"
                "4. 只依据节选内容，不要编造；节选里没有的就说「该制度未规定」；\n"
                "5. 输出格式：\n问：<问句>\n答：<答案>"
            )
            txt = call(prompt)
            if "答：" not in txt:
                continue
            q, _, a = txt.partition("答：")
            q = q.replace("问：", "").strip().splitlines()[0] if q.strip() else ""
            a = scrub(a.strip())
            if len(q) < 6 or len(a) < 250:
                continue
            rows.append({"prompt": f"问：{q}\n答：", "answer": a,
                         "tag": "internal", "source": f"oss_rules:{title[:40]}"})
            log.append({"file": title, "chunk": k, "q_len": len(q), "a_len": len(a)})
            print(f"  {title[:26]:<28} 块{k} · 问 {len(q)} 字 · 答 {len(a)} 字", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    import statistics
    L = [x["a_len"] for x in log] or [0]
    print(f"\n共 {len(rows)} 条 · 答案中位数 {int(statistics.median(L))} 字 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
