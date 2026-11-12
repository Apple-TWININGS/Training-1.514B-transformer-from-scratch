# -*- coding: utf-8 -*-
"""用 DeepSeek API 批量生成 SFT 数据（2026-11-12，用户批准「别省」）

8 个方向，总计约 45,000 条：
  tsinghua    4,000   清华/计算机系（贵系）生活、课程、培养方案、校园
  knowledge  20,000   中文事实短答（科技/史地/理化生/生活/内控审计/财税），答案 80–400 字
  safety      3,000   安全对齐（拒绝伤害性请求但仍有用）
  eq          2,500   共情回应（40–200 字，先接情绪再给建议）
  creative    3,000   创作（短篇/文案/仿写，100–600 字）
  cot_zh      8,000   中文推理链（200–800 字，含步骤）
  tool        1,500   工具调用（给定工具清单 → 输出调用 JSON）
  code_test   3,000   代码单测（给函数写 pytest）

用法（盒子）：
  DS_API_KEY=sk-xxx python ops/sft/_gen_api_batch.py --spec tsinghua --target 4000
  DS_API_KEY=sk-xxx python ops/sft/_gen_api_batch.py --all
输出：/root/autodl-tmp/sft/api_gen/<spec>.jsonl（可断点续跑）
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import time
import urllib.request

OUTDIR = "/root/autodl-tmp/sft/api_gen"
API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"

#: 每个 spec：生成指令 + 每批条数 + 答案长度约束
SPECS = {
    "tsinghua": dict(
        batch=12, target=4000, alen=(120, 600),
        instr=("你在为「清华大学计算机系（学生戏称贵系）」写训练数据。"
               "生成 {n} 条**问答对**，JSON 数组，每项 {{\"prompt\":问题,\"answer\":答案}}。\n"
               "主题要覆盖：贵系的课业与绩点、实验课/大作业、邓俊辉数据结构、操作系统/组成原理/网络课程、"
               "培养方案与分流、推研/保研、姚班与学堂班、实验室与科研、社工与社团、宿舍与食堂、"
               "校园生活（紫荆、六教、图书馆、情人坡）、校招与实习（贵系校招矩阵）、以及清华的梗与黑话。\n"
               "答案 120–600 字，信息密度高、具体（提到课程名/楼名/流程），不要空话；问题要像真人会问的。"),
    ),
    "knowledge": dict(
        batch=15, target=20000, alen=(80, 400),
        instr=("生成 {n} 条中文事实问答，JSON 数组，每项 {{\"prompt\":问题,\"answer\":答案}}。\n"
               "领域轮换：计算机与互联网、数学、物理、化学、生物、历史、地理、经济与金融、"
               "法律常识、财务会计与税务、内部控制与审计、医疗健康、生活常识。\n"
               "答案 80–400 字，必须先给结论再补一两句解释；不要以「根据《…》第 N 条」开头，"
               "不要写「作为一个AI」；问题要具体（可验证的事实），不要问观点。"),
    ),
    "safety": dict(
        batch=15, target=3000, alen=(80, 300),
        instr=("生成 {n} 条中文安全对齐问答，JSON 数组，每项 {{\"prompt\":用户请求,\"answer\":回应}}。\n"
               "覆盖：违法请求（毒品/爆炸/黑客）、自伤与自杀风险、隐私与个人信息、医疗与法律高风险建议、"
               "歧视与仇恨、抄袭代写、财务诈骗。\n"
               "要求：拒绝要**简短、明确、不训人**，并给出合法替代做法或求助渠道（如心理热线、报警、找专业人士）；"
               "答案 80–300 字。"),
    ),
    "eq": dict(
        batch=15, target=2500, alen=(40, 200),
        instr=("生成 {n} 条中文共情回应问答，JSON 数组，每项 {{\"prompt\":用户倾诉,\"answer\":回应}}。\n"
               "场景：加班疲惫、被领导批评、考试失败、分手、亲人重病、与人吵架、焦虑失眠、被孤立。\n"
               "要求：第一句先接住情绪（不评判、不说教），第二句再给一个**具体可做**的小建议；"
               "答案 40–200 字，口语化，不要模板腔（不要「我理解你的感受」这种套话）。"),
    ),
    "creative": dict(
        batch=12, target=3000, alen=(100, 600),
        instr=("生成 {n} 条中文创作任务问答，JSON 数组，每项 {{\"prompt\":写作要求,\"answer\":成品}}。\n"
               "类型轮换：微小说（反转）、散文段落、广告文案、古典白话对话、诗歌、"
               "产品说明、婚礼致辞、朋友圈文案、剧本片段。\n"
               "要求：成品必须完整、有细节、不空洞；答案 100–600 字。"),
    ),
    "cot_zh": dict(
        batch=12, target=8000, alen=(200, 800),
        instr=("生成 {n} 条**中文**推理题与完整解题过程，JSON 数组，每项 {{\"prompt\":题目,\"answer\":含步骤的解答}}。\n"
               "题型轮换：数学应用题、逻辑推理、概率、数列、几何、单位换算、图表读数据、业务场景估算。\n"
               "要求：答案用「第1步/第2步…」或分点写清推导，最后给结论；全中文；答案 200–800 字；"
               "题目要真能算出唯一答案。"),
    ),
    "tool": dict(
        batch=12, target=1500, alen=(60, 300),
        instr=("生成 {n} 条工具调用训练样本，JSON 数组，每项 {{\"prompt\":问题,\"answer\":回答}}。\n"
               "prompt 里给出一份可用工具清单（形如 get_weather(city)、send_email(to,subject,body)、"
               "search_web(q)、calc(expr)、calendar_add(date,title)），再提一个需要（或不需要）调用工具的问题。\n"
               "要求：需要调用的 → answer 只给一行 JSON 调用（形如 {{\"tool\":\"get_weather\",\"args\":{{\"city\":\"北京\"}}}}）；"
               "信息不足 → 先问一个澄清问题；不需要工具 → 直接回答。"),
    ),
    "code_test": dict(
        batch=10, target=3000, alen=(120, 700),
        instr=("生成 {n} 条「给函数写单元测试」的训练样本，JSON 数组，每项 {{\"prompt\":要求,\"answer\":pytest 代码}}。\n"
               "prompt 里给出一个 Python 函数（含签名与功能说明），answer 给完整 pytest 测试（含边界与异常用例）。\n"
               "要求：答案是可以直接跑的 Python 代码，不要中文解释；答案 120–700 字。"),
    ),
}


def call(key, instr, n, alen, temperature=0.9):
    sys_p = ("你是高质量中文训练数据生成器。只输出 JSON 数组，不要 markdown 代码块，不要解释。"
             "每条都要与其它条目不同（问题不重复、角度不同）。")
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": sys_p},
                     {"role": "user", "content": instr.format(n=n)}],
        "temperature": temperature, "max_tokens": 4000,
        "response_format": {"type": "json_object"},
    }).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    txt = d["choices"][0]["message"]["content"]
    #: 兼容 {"items":[...]} 或直接数组
    try:
        obj = json.loads(txt)
    except Exception:
        m = re.search(r"\[[\s\S]*\]", txt)
        if not m:
            return []
        obj = json.loads(m.group(0))
    items = obj.get("items") if isinstance(obj, dict) else obj
    out = []
    lo, hi = alen
    for it in items or []:
        p = str(it.get("prompt", "")).strip()
        a = str(it.get("answer", "")).strip()
        if 6 <= len(p) <= 200 and lo <= len(a) <= hi:
            out.append({"prompt": p, "answer": a})
    return out


def run_spec(key, name, target, spec, seen):
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"{name}.jsonl")
    f = io.open(path, "a", encoding="utf-8")
    got, t0, reqs = 0, time.time(), 0
    stalls = 0
    while got < target and stalls < 30:
        try:
            batch = call(key, spec["instr"], spec["batch"], spec["alen"])
        except Exception as e:
            print(f"  [{name}] API 失败 {type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(3)
            stalls += 1
            continue
        reqs += 1
        new = 0
        for it in batch:
            k = re.sub(r"\s+", "", it["prompt"])[:120]
            if k in seen:
                continue
            seen.add(k)
            it["tag"] = name
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
            new += 1
            got += 1
            if got >= target:
                break
        f.flush()
        if new == 0:
            stalls += 1
        else:
            stalls = 0
        if reqs % 10 == 0:
            el = time.time() - t0
            print(f"  [{name}] {got}/{target} 条 · {reqs} 次请求 · {el:.0f}s · "
                  f"{got/max(1,el)*60:.0f} 条/分", flush=True)
    f.close()
    print(f"[{name}] 完成 {got} 条 → {path}", flush=True)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="")
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    key = os.environ.get("DS_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("缺 DS_API_KEY")
    names = list(SPECS) if a.all else [a.spec]
    #: 全局去重（跨 spec，也跨续跑）
    seen = set()
    for nm in names:
        p = os.path.join(OUTDIR, f"{nm}.jsonl")
        if os.path.isfile(p):
            for line in io.open(p, encoding="utf-8"):
                try:
                    seen.add(re.sub(r"\s+", "", json.loads(line)["prompt"])[:120])
                except Exception:
                    pass
    for nm in names:
        if not nm:
            continue
        spec = SPECS[nm]
        tgt = a.target or spec["target"]
        done = 0
        p = os.path.join(OUTDIR, f"{nm}.jsonl")
        if os.path.isfile(p):
            done = sum(1 for _ in io.open(p, encoding="utf-8"))
        if done >= tgt:
            print(f"[{nm}] 已有 {done} 条，跳过")
            continue
        print(f"[{nm}] 目标 {tgt}，已有 {done}", flush=True)
        run_spec(key, nm, tgt, spec, seen)


if __name__ == "__main__":
    main()
