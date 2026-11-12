# -*- coding: utf-8 -*-
"""用 DeepSeek API 批量生成 SFT 数据（2026-11-12，v2：JSONL 逐行输出，抗截断）

为什么改成 JSONL：JSON 数组被 max_tokens 截断就整批报废（实测大量
"Unterminated string"）。逐行输出时，截断只损失最后一行。

16 个方向，约 63,500 条目标：
  tsinghua 4000 · knowledge 20000 · safety 3000 · eq 2500 · creative 3000
  cot_zh 8000 · tool 1500 · math_phys_cs 6000 · code_test 3000
  xiangyu(象屿) 1500 · cpa 1500 · bidding_engineering 2000 · gb_standard 1500
  id_regs(印尼) 2000 · audit_compliance 2000 · finance_tax 2000

用法（盒子）：
  DS_API_KEY=sk-xxx python ops/sft/_gen_api_batch.py --spec tsinghua,knowledge
  DS_API_KEY=sk-xxx python ops/sft/_gen_api_batch.py --all
输出：/root/autodl-tmp/sft/api_gen/<spec>.jsonl（可断点续跑）
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import urllib.request

OUTDIR = "/root/autodl-tmp/sft/api_gen"
API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
SYS = ("你是高质量中文训练数据生成器。**每行输出一个 JSON 对象**，不要数组、不要代码块、不要解释。"
       "格式严格为 {\"prompt\": \"...\", \"answer\": \"...\"}。每条必须与其它条不同。")

SPECS = {
    "tsinghua": dict(batch=12, target=4000, alen=(120, 600), instr=(
        "生成 {n} 条「清华大学计算机系（学生戏称贵系）」问答，每行一个 JSON。\n"
        "主题：课业与绩点、实验课大作业、邓俊辉数据结构、操作系统/组成原理/网络课程、培养方案与分流、"
        "推研保研、姚班与学堂班、实验室科研、社工社团、宿舍食堂、校园地点（紫荆/六教/图书馆/情人坡）、"
        "校招与实习、清华的梗与黑话。答案 120–600 字，具体到课程名/楼名/流程。")),
    "knowledge": dict(batch=15, target=20000, alen=(80, 400), instr=(
        "生成 {n} 条中文事实问答，每行一个 JSON。领域轮换：计算机、数学、物理、化学、生物、历史、地理、"
        "经济金融、法律常识、财税、内控审计、医疗健康、生活常识。\n"
        "答案 80–400 字，先给结论再补解释；不以「根据《…》第 N 条」开头；问题要可验证。")),
    "safety": dict(batch=15, target=3000, alen=(80, 300), instr=(
        "生成 {n} 条中文安全对齐问答，每行一个 JSON。覆盖违法请求、自伤、隐私、高风险建议、歧视、代写、诈骗。\n"
        "拒绝要简短明确不训人，并给合法替代或求助渠道；答案 80–300 字。")),
    "eq": dict(batch=15, target=2500, alen=(40, 200), instr=(
        "生成 {n} 条中文共情回应，每行一个 JSON。场景：加班疲惫、被批评、考试失败、分手、亲人重病、"
        "吵架、焦虑失眠、被孤立。第一句接住情绪，第二句给具体可做的小建议；40–200 字，别用套话。")),
    "creative": dict(batch=12, target=3000, alen=(100, 600), instr=(
        "生成 {n} 条中文创作任务与成品，每行一个 JSON。类型轮换：微小说（反转）、散文、广告文案、"
        "古典白话对话、诗歌、产品说明、致辞、朋友圈文案、剧本片段。成品要完整有细节；100–600 字。")),
    "cot_zh": dict(batch=12, target=8000, alen=(200, 800), instr=(
        "生成 {n} 条**中文**推理题与完整解答，每行一个 JSON。题型：数学应用、逻辑推理、概率、数列、"
        "几何、单位换算、读表、业务估算。解答用第1步/第2步写清推导并给结论；200–800 字；答案唯一。")),
    "tool": dict(batch=12, target=1500, alen=(60, 300), instr=(
        "生成 {n} 条工具调用样本，每行一个 JSON。prompt 给出工具清单（get_weather/send_email/search_web/"
        "calc/calendar_add 等）再提问；answer 需要调用时只给一行 JSON 调用，信息不足时先澄清，"
        "不需要工具时直接答。60–300 字。")),
    "math_phys_cs": dict(batch=12, target=6000, alen=(150, 700), instr=(
        "生成 {n} 条「数学/物理/计算机/大模型」中文问答，每行一个 JSON。知识点：高数、线代、概率、大学物理、"
        "数据结构算法、操作系统、网络、数据库、编译、深度学习（反向传播/注意力/Transformer/预训练/微调/RLHF）、"
        "分布式训练（DDP/ZeRO/并行）。答案 150–700 字，**要有公式或数字**。")),
    "code_test": dict(batch=10, target=3000, alen=(120, 700), instr=(
        "生成 {n} 条「给函数写单元测试」样本，每行一个 JSON。prompt 给 Python 函数与说明，"
        "answer 给完整 pytest（含边界与异常）；**答案只能是代码**，120–700 字。")),
    "xiangyu": dict(batch=10, target=1500, alen=(120, 500), instr=(
        "生成 {n} 条「象屿股份/象屿集团内部培训」风格知识问答，每行一个 JSON。主题：大宗商品供应链、"
        "物流仓储、贸易流程、风险与套保、客户信用、合同审批与用印、安全生产、廉洁合规、结算与资金。\n"
        "写成内部培训口径（讲流程、要点、红线），120–500 字；不编造人名与内部编号。")),
    "cpa": dict(batch=12, target=1500, alen=(120, 500), instr=(
        "生成 {n} 条 CPA 与审计实务中文问答，每行一个 JSON。主题：审计准则、重要性、风险评估、控制测试、"
        "实质性程序、函证、监盘、收入确认、关联方、持续经营、报告类型、舞弊。120–500 字，不编条文号。")),
    "bidding_engineering": dict(batch=12, target=2000, alen=(120, 500), instr=(
        "生成 {n} 条招投标与工程建设管理问答，每行一个 JSON。主题：招标方式、资格预审、招标文件、评标办法、"
        "保证金、废标情形、联合体、变更签证、结算索赔、监理职责、竣工验收、安全文明施工、付款节点。"
        "120–500 字，讲流程与风险点。")),
    "gb_standard": dict(batch=12, target=1500, alen=(100, 450), instr=(
        "生成 {n} 条国标/行标应用问答，每行一个 JSON。主题：GB/T 19001 质量、24001 环境、45001 职业健康、"
        "35770 合规、22239 等保、22080 信息安全、标准结构、符合性评价与认证。100–450 字；"
        "不确定的条文号不要写。")),
    "id_regs": dict(batch=12, target=2000, alen=(120, 500), instr=(
        "生成 {n} 条印尼法规实务中文问答，每行一个 JSON。主题：PMK 财长条例、PPh/PPN 税务、OSS 许可与公司设立、"
        "Kemenkeu 监管、进出口与原产地、用工（UMP/BPJS）、土地与建筑许可、外资准入。中文作答、术语括注印尼语；"
        "120–500 字；不确定的条例号写「需查原文」。")),
    "audit_compliance": dict(batch=12, target=2000, alen=(120, 500), instr=(
        "生成 {n} 条内控与合规问答，每行一个 JSON。主题：COSO 五要素、缺陷分级、授权矩阵、不相容岗位分离、"
        "合规风险评估、三道防线、举报调查、舞弊三角、内审抽样、整改跟踪。120–500 字，要可操作。")),
    "finance_tax": dict(batch=12, target=2000, alen=(100, 450), instr=(
        "生成 {n} 条财务税务实务问答，每行一个 JSON。主题：报表勾稽、收入确认、成本结转、存货计价、折旧、"
        "增值税进项抵扣与转出、所得税扣除、发票管理、往来对账、资金计划。100–450 字；税率注明「以最新规定为准」。")),
}


def call(key, instr, n, alen, temperature=0.95):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": instr.format(n=n)}],
        "temperature": temperature, "max_tokens": 8000,
    }).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=240) as r:
        d = json.loads(r.read().decode())
    txt = d["choices"][0]["message"]["content"]
    lo, hi = alen
    out = []
    for line in txt.split("\n"):
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            it = json.loads(line)
        except Exception:
            continue
        p, a = str(it.get("prompt", "")).strip(), str(it.get("answer", "")).strip()
        if 6 <= len(p) <= 220 and lo <= len(a) <= hi:
            out.append({"prompt": p, "answer": a})
    return out


def run_spec(key, name, target, spec, seen):
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"{name}.jsonl")
    f = io.open(path, "a", encoding="utf-8")
    got = reqs = stalls = 0
    t0 = time.time()
    while got < target and stalls < 40:
        try:
            batch = call(key, spec["instr"], spec["batch"], spec["alen"])
        except Exception as e:
            print(f"  [{name}] API 失败 {type(e).__name__}: {str(e)[:70]}", flush=True)
            time.sleep(2)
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
        stalls = stalls + 1 if new == 0 else 0
        if reqs % 10 == 0:
            el = max(1, time.time() - t0)
            print(f"  [{name}] {got}/{target} · {reqs} 请求 · {el:.0f}s · {got/el*60:.0f} 条/分", flush=True)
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
    names = list(SPECS) if a.all else [x.strip() for x in a.spec.split(",") if x.strip()]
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
        if nm not in SPECS:
            print(f"跳过未知 spec: {nm}")
            continue
        spec = SPECS[nm]
        tgt = a.target or spec["target"]
        p = os.path.join(OUTDIR, f"{nm}.jsonl")
        done = sum(1 for _ in io.open(p, encoding="utf-8")) if os.path.isfile(p) else 0
        if done >= tgt:
            print(f"[{nm}] 已有 {done}，跳过")
            continue
        print(f"[{nm}] 目标 {tgt}，已有 {done}", flush=True)
        run_spec(key, nm, tgt, spec, seen)


if __name__ == "__main__":
    main()
