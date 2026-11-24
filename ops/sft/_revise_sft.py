# -*- coding: utf-8 -*-
"""SFT 数据「质量编辑」：把短句与科普类答案逐条过一遍（2026-11-24，API，无 GPU）。

规则（编辑，不是重写）：
1. 禁止同义反复：「X 位于 X 所在地」这种直接判废；
2. 事实自洽：年份、人物、地点、数字不能互相矛盾；不确定的写成「我不确定」；
3. 短句（人设类）：1–2 句、口语、不出现 模型/AI/参数/机柜/人形/服务器；
4. 科普类：第一句给结论，第二三句解释；≤120 字；不堆术语；
5. 保留原有信息点，不新增未经证实的事实；不改变 prompt。
6. 输出 {"prompt","answer","tag","revised":true/false}

用法（021）：
  DEEPSEEK_API_KEY=sk-... python ops/sft/_revise_sft.py \
      --src /root/autodl-tmp/sft/extra_20261124/patch_set2.jsonl \
      --out /root/autodl-tmp/sft/extra_20261124/patch_set2_rev.jsonl \
      --tags intro_fact core_fact persona
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import re
import time
import urllib.request

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ.get("DEEPSEEK_API_KEY", "")
MODEL = "deepseek-chat"
SYS = (
    "你是中文 SFT 数据编辑。给你一条「问/答」，只改答案，不改问题。规则：\n"
    "1) 删掉同义反复（例如「X 位于 X 所在地」）；\n"
    "2) 事实必须自洽：年份/人物/地点/数字不能矛盾；没把握就写「这个我不确定」；\n"
    "3) 人设类答案 1–2 句、口语；绝不出现 模型/AI/参数/机柜/人形/服务器；\n"
    "4) 科普类：第一句给结论，再一到两句解释，≤120 字；\n"
    "5) 不新增未经证实的事实；保留原信息点；不要客套话、不要编号、不要 emoji。\n"
    "输出一行 JSON：{\"answer\": \"改好的答案\", \"revised\": true|false}（没改动就 false）。"
)
BANNED = re.compile(r"模型|AI|人工智能|参数|机柜|人形|服务器")
TAUTO = re.compile(r"(.{2,12})(位于|在)\1(所在地|境内)")
BAD_OPEN = re.compile(r"^(作为|首先|其次|总之|希望对你有帮助)")


def call(prompt: str, answer: str) -> tuple[str, bool]:
    ask = f"问题：{prompt}\n原答案：{answer}"
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": ask}],
                       "temperature": 0.3, "max_tokens": 400}).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        txt = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return answer, False
    try:
        o = json.loads(m.group(0))
    except Exception:
        return answer, False
    new = str(o.get("answer") or "").strip()
    if not new or len(new) < 4 or len(new) > 400:
        return answer, False
    return new, bool(o.get("revised"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not KEY:
        raise SystemExit("缺 DEEPSEEK_API_KEY")
    want = {t.strip() for t in a.tags.split(",") if t.strip()}
    rows = [json.loads(l) for l in pathlib.Path(a.src).open(encoding="utf-8") if l.strip()]
    if want:
        rows = [r for r in rows if str(r.get("tag")) in want]
    if a.limit:
        rows = rows[:a.limit]
    print(f"待修 {len(rows)} 条（tags={want or '全部'}）", flush=True)
    t0 = time.time()
    changed = 0

    def job(r):
        try:
            return r, *call(str(r["prompt"]), str(r["answer"]))
        except Exception:
            return r, str(r["answer"]), False

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, (r, ans, revised) in enumerate(ex.map(job, rows), 1):
            #: 校验：改后不能引入违禁词/同义反复
            if revised and (BANNED.search(ans) or TAUTO.search(ans) or BAD_OPEN.search(ans)):
                ans, revised = str(r["answer"]), False
            if revised:
                changed += 1
            o = {"prompt": r["prompt"], "answer": ans, "tag": r.get("tag", ""), "revised": revised}
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
            if i % 200 == 0:
                f.flush()
                print(f"  {i}/{len(rows)} · 改动 {changed} · {time.time()-t0:.0f}s", flush=True)
    print(f"✓ {out}: {len(rows)} 条，改动 {changed}（{changed/max(1,len(rows))*100:.0f}%）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
