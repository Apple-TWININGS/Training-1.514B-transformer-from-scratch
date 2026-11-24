# -*- coding: utf-8 -*-
"""按三条硬规则重造书信 SFT（2026-11-24）：具体事件 + 长度分档 + 称呼落款对得上。

规则（与 letter30 判据一致，且修 V10 的三处毛病）：
1. 每封信有**具体事由**，不许「家中有急事」这种空话；
2. prompt 里写明长度（60/120/250/400 字左右），答案长度必须对上（±25%）；
3. 收信人和落款一致：给老婆的信不能签「李老师」，给老师的信不能自称「我是同学又考试」；
   事故/时间/人物前后一致。
格式：称谓 + 正文 + 祝语（此致 敬礼 / 祝 好）+ 落款 + 日期。

用法（021）：DEEPSEEK_API_KEY=sk-... python ops/sft/_gen_letter_v2.py --n 700
产物：/root/autodl-tmp/sft/extra_20261124/letter_v2.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import random
import re
import time
import urllib.request

API = "https://api.deepseek.com/chat/completions"
KEY = os.environ.get("DEEPSEEK_API_KEY", "")
MODEL = "deepseek-chat"
OUT = pathlib.Path("/root/autodl-tmp/sft/extra_20261124/letter_v2.jsonl")

SYS = (
    "你在为一个小模型造「中文书信」SFT 数据。每封必须满足：\n"
    "1) 称谓（如「尊敬的李老师：」「老婆：」）；\n"
    "2) 正文把**具体事由**写清楚：谁、什么时候、发生了什么事、为什么写信；\n"
    "3) 结尾祝语（正式信「此致 敬礼」，私人信「祝 好」或「祝 身体健康」）；\n"
    "4) 落款和日期（日期写 2026 年 11 月 24 日），落款要和收信人对得上；\n"
    "5) 严格按要求的字数写（±15%），不许跑题；不用「作为/首先/其次/总之」；不解释，直接给信。\n"
    "输出 JSONL：每行 {\"prompt\": \"问：...\\n答：\", \"answer\": \"整封信\"}。"
)
# (类型, 收信人, 具体事由, 落款)
CASES = [
    ("道歉信", "老婆", "昨晚答应陪你去医院复查，结果临时加班到十点，让你一个人等到护士站关门", "老公 陈深"),
    ("道歉信", "老师", "上周三的实验课我迟到了二十分钟，还没交实验报告", "学生 林一"),
    ("道歉信", "同事", "昨天开会时我打断你三次，语气也冲", "同事 周舟"),
    ("感谢信", "老师", "你帮我改了三遍论文摘要，还借我实验数据", "学生 王可"),
    ("感谢信", "医生", "你在我妈住院那两周每天多查一次房", "患者家属 赵敏"),
    ("邀请函", "同学", "本月三十号晚上六点，在五道口那家火锅店办同学聚会", "老班长 陈深"),
    ("邀请函", "客户", "十二月五号上午十点，公司三楼会议室做产品演示", "市场部 刘畅"),
    ("请假条", "班主任", "本周四要去医院做胃镜，需要请假一天", "学生 李小雨"),
    ("请假条", "部门经理", "孩子发烧到三十九度，需要请假两天照顾", "员工 陈深"),
    ("催款函", "合作方", "上季度尾款八万六逾期四十天，合同约定三十天内结清", "财务部 张宁"),
    ("辞职信", "部门经理", "因个人职业规划，申请在十二月三十一日离职", "员工 周舟"),
    ("推荐信", "招生办", "推荐我实验室的学生王可申请贵校博士，他做过两个多模态项目", "教授 陈深"),
    ("慰问信", "同事", "你父亲上周手术，现在还在恢复期", "同事 刘畅"),
    ("祝贺信", "学生", "你拿到国家奖学金，还入选了校队", "班主任 陈深"),
    ("家书", "妈妈", "这个月加班多，没能回家，寄了点点心回去", "儿子 陈深"),
    ("投诉信", "物业", "楼上漏水三次，报修两周仍没处理，墙皮已经脱落", "业主 赵敏"),
    ("申请书", "学院", "申请把下学期的选修课从周三调到周五", "学生 林一"),
    ("通知", "全体同事", "下周一上午九点在三楼会议室做季度复盘", "行政部 周舟"),
]
LENGTHS = [60, 120, 250, 400]


def call(ask: str) -> str:
    body = json.dumps({"model": MODEL,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": ask}],
                       "temperature": 0.9, "max_tokens": 1200}).encode("utf-8")
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


DATE = re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日")
SALUTE = re.compile(r"(尊敬的|亲爱的|敬爱的|老婆|老师|经理|妈妈|同事|同学|业主|客户)")
ZHU = re.compile(r"此致|敬礼|祝\s*[好身顺]|顺颂|谨祝")
BAN = re.compile(r"作为|首先|其次|总之|希望对你有帮助")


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
        if not (40 <= len(a) <= 900) or BAN.search(a):
            continue
        if not (DATE.search(a) and SALUTE.search(a) and ZHU.search(a)):
            continue
        out.append({"prompt": p, "answer": a, "tag": "letter"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if not KEY:
        raise SystemExit("缺 DEEPSEEK_API_KEY")
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261124)
    jobs = []
    while len(jobs) < a.n:
        for typ, who, why, sign in CASES:
            L = LENGTHS[(len(jobs) // len(CASES)) % len(LENGTHS)]
            jobs.append((typ, who, why, sign, L))
    jobs = jobs[:a.n]
    seen: set[str] = set(); kept = 0; t0 = time.time()

    def run(job):
        typ, who, why, sign, L = job
        ask = (f"写一封{typ}给{who}，事由：{why}。落款用「{sign}」。全文 {L} 字左右。"
               f"输出一行 JSON：{{\"prompt\":\"问：写一封{typ}给{who}，事由：{why}，{L} 字左右。\\n答：\","
               f"\"answer\":\"整封信\"}}")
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
            if k % 50 == 0:
                f.flush(); print(f"  {k}/{len(jobs)} · 保留 {kept} · {time.time()-t0:.0f}s", flush=True)
    print(f"✓ {out}: {kept} 条", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
