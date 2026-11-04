"""印尼法规条文 → 中文要点（保留印尼原文），供 RAG 与 SFT 双语使用。

为什么值得花 API 钱
------------------
其余语料都已经是中文了，只有印尼法规是纯外语。而中文员工真正需要的是
「这条印尼法规到底说了什么，对冶炼厂意味着什么」——原文照抄没有用。

做法
----
每条 Pasal 一次调用，要求输出**中文要点 + 保留关键术语的印尼原文**：
  · 不许编造条款号或数字
  · 术语首次出现时给「中文（印尼语）」
  · 长条文压到 300–600 字，但保留「必须 / 禁止 / 期限 / 罚则」这类硬约束

输出
----
`id_regs_zh.jsonl`：{citation, year, pasal, bab, text_id, text_zh, ...}
支持断点续跑（已存在的 citation+pasal 跳过）。

    DEEPSEEK_KEY=... py _translate_id_regs.py --workers 10
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import threading
import time
import urllib.request

API = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
SYS = """你是中印尼法律与合规专家，为在印尼的中资冶炼企业提供法规解读。

把用户给出的**印尼法规条文**翻译并解读成中文，要求：
1. 先用 1–2 句说清「这条规定了什么」
2. 再列要点，每条保留关键术语的印尼原文，写成「中文（Indonesia）」
3. **必须保留硬约束**：期限、金额、比例、罚则、审批主体、许可证名称，一个数字都不许改
4. 最后一句说「对冶炼厂的影响」——如果这条明显不涉及企业义务就写「与企业义务无关」
5. **严禁编造**条文号、金额、期限；原文没有的信息不要补

输出格式（严格遵守）：
【一句话】……
【要点】
1. ……
2. ……
【影响】……"""


def call(key: str, text: str, retries: int = 3) -> tuple[str, int]:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": f"印尼法规条文：\n{text[:3500]}"}],
        "max_tokens": 1800, "temperature": 0.2,
    }).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(API, data=body, headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"], int(
                d.get("usage", {}).get("completion_tokens", 0))
        except Exception as exc:
            if i == retries - 1:
                return f"__ERR__ {type(exc).__name__} {str(exc)[:100]}", 0
            time.sleep(2 ** i)
    return "__ERR__", 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\_work\id_regs\id_regs.jsonl")
    ap.add_argument("--out", default=r"D:\_work\id_regs\id_regs_zh.jsonl")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    key = os.environ.get("DEEPSEEK_KEY", "")
    if not key:
        raise SystemExit("缺 DEEPSEEK_KEY")

    rows = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    out = pathlib.Path(a.out)
    done: set[tuple] = set()
    if out.is_file():
        for l in open(out, encoding="utf-8"):
            try:
                r = json.loads(l)
                done.add((r["citation"], r.get("pasal", "")))
            except Exception:
                continue
    todo = [r for r in rows if (r["citation"], r.get("pasal", "")) not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"总 {len(rows):,} 条 · 已完成 {len(done):,} · 本次处理 {len(todo):,}", flush=True)

    lock = threading.Lock()
    stat = {"ok": 0, "err": 0, "tok": 0}
    t0 = time.time()

    def work(r: dict) -> None:
        zh, tok = call(key, r["text_id"])
        if zh.startswith("__ERR__"):
            with lock:
                stat["err"] += 1
            return
        rec = dict(r)
        rec["text_zh"] = zh
        rec["out_tokens"] = tok
        with lock:
            stat["ok"] += 1
            stat["tok"] += tok
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if stat["ok"] % 100 == 0:
                el = (time.time() - t0) / 60
                print(f"  {stat['ok']:,}/{len(todo):,} · {el:.1f} 分钟 · "
                      f"{stat['tok']:,} token", flush=True)

    threads = []
    for r in todo:
        while len([t for t in threads if t.is_alive()]) >= a.workers:
            time.sleep(0.2)
        t = threading.Thread(target=work, args=(r,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    print(f"\n完成 {stat['ok']:,} · 失败 {stat['err']:,} · 输出 {stat['tok']:,} token")
    print(f"用时 {(time.time()-t0)/60:.1f} 分钟 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
