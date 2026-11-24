# -*- coding: utf-8 -*-
"""造中文书信 SFT 数据（2026-11-24，API，无 GPU）。

背景：V10 里书信只有 475 条，letter30 只过 2/30（L12 邀请函、L22 公文函）。
格式硬要求（与 letter30 判据一致）：
  称谓 + 正文（分点或分段）+ 结尾祝语（此致/敬礼 或 祝…）+ 落款 + 日期；
  200 字以内；不用「作为/首先/其次/总之」；不解释，直接给信。
产物：/root/autodl-tmp/sft/extra_20261124/letter_sft.jsonl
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
OUT = pathlib.Path("/root/autodl-tmp/sft/extra_20261124/letter_sft.jsonl")

SYS = (
    "你在为一个小模型造「中文书信」SFT 数据。规则：\n"
    "1) 必须有称谓（如「尊敬的张老师：」「亲爱的妈妈：」）；\n"
    "2) 正文 2–4 句，事情说清楚，可分点；\n"
    "3) 结尾必须有祝语：正式信用「此致 敬礼」，私人信用「祝 好」或「祝 身体健康」；\n"
    "4) 必须有落款（如「王小明」）和日期（写「2026 年 11 月 24 日」这种）；\n"
    "5) 全文 ≤200 字；不用「作为」「首先」「其次」「总之」；不解释，直接给信。\n"
    "输出 JSONL：每行 {\"prompt\": \"问：...\\n答：\", \"answer\": \"整封信\"}。"
)
TYPES = [
    "请假条（病假）", "请假条（事假）", "调课申请", "奖学金申请", "助学金申请",
    "实习证明申请", "离职申请", "辞职信", "道歉信（迟到）", "道歉信（说错话）",
    "感谢信（老师）", "感谢信（同事）", "邀请函（学术讲座）", "邀请函（婚礼）", "邀请函（同学聚会）",
    "通知书（放假）", "通知书（会议）", "提醒函（交材料）", "催款函", "推荐信",
    "慰问信（生病）", "慰问信（家事）", "祝贺信（升学）", "祝贺信（升职）", "家书（报平安）",
    "家书（要生活费）", "投诉信（快递）", "投诉信（租房）", "申请调岗", "感谢信（医生）",
    "公文函（商洽）", "公文函（回复）", "申请书（入党）", "结业证明申请", "贫困证明申请",
]


def call(ask: str) -> str:
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": ask}],
                       "temperature": 0.95, "max_tokens": 700}).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


BAN = re.compile(r"作为|首先|其次|总之|希望对你有帮助")
DATE = re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日|\d{4}-\d{1,2}-\d{1,2}")
SALUTE = re.compile(r"(尊敬的|亲爱的|敬爱的|老师|同学|领导|经理|妈妈|爸爸|您好：|你们好：)")


def parse(text: str):
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        p, a = str(o.get("prompt") or ""), str(o.get("answer") or "").strip()
        if not p.startswith("问：") or "答：" not in p:
            continue
        if not (80 <= len(a) <= 260):
            continue
        if BAN.search(a) or not DATE.search(a) or not SALUTE.search(a):
            continue
        if not re.search(r"此致|敬礼|祝\s*[好身]|顺颂|谨祝", a):
            continue
        out.append({"prompt": p, "answer": a, "tag": "letter"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if not KEY:
        raise SystemExit("缺 DEEPSEEK_API_KEY")
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(t, i) for i in range(a.rounds) for t in TYPES]
    seen: set[str] = set(); kept = 0; t0 = time.time()

    def run(job):
        topic, _ = job
        ask = (f"写 {a.batch} 封「{topic}」，每封一个 JSON，prompt 以「问：」开头、内含换行加「答：」，"
               f"answer 是整封信，必须带称谓、祝语、落款、日期。场景要各不相同。")
        try:
            return parse(call(ask))
        except Exception:
            return []

    with out.open("w", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, recs in enumerate(ex.map(run, jobs), 1):
            for r in recs:
                h = (r["prompt"] + r["answer"])[:200]
                if h in seen:
                    continue
                seen.add(h); kept += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 30 == 0:
                f.flush(); print(f"  {k}/{len(jobs)} · 保留 {kept} · {time.time()-t0:.0f}s", flush=True)
    print(f"✓ {out}: {kept} 条", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
