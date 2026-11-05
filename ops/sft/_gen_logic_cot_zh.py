"""生成「中文逻辑推理 CoT」——¥300 定向数据。

为什么不用它扩通用 cot_math
--------------------------
现有 cot_math 0.28B，加 37.5M 只到 0.32B，epochs 从 2.77 降到 2.45，杯水车薪。
而 bench 的 logic 40 题我们得 0 分——**缺的是「中文多步推理」这种特定形态**。

题型设计（对齐 bench_logic 实测失败的 16 类）
------------------------------------------
1. 多步代入     — 三人说真话、谁在哪一层
2. 状态追踪     — 蜡烛、水位、过河
3. 歧义消解     — 他指谁、句法歧义
4. 递归/自指    — 自指悖论、汉诺塔、递推
5. 反事实       — 没有月亮、MPemba
6. 变体识别     — 条件矛盾时要指出「无解」而不是硬答

关键要求（这是 LIMO 的思路）
--------------------------
· 必须**一步步**，每步写出「所以」「因为」
· 必须**验证**：给出答案后回代检查
· 条件不足时必须**指出缺什么**，不许编
· 禁止跳步、禁止直接给答案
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
import urllib.error
import urllib.request

API = "https://api.deepseek.com/chat/completions"

SYSTEM = """你是一位擅长把推理过程写清楚的老师。你的任务是给一道题写出**完整、可验证、一步一步**的解答。

硬性要求：
1. **必须分步**，用「第1步」「第2步」…编号，每一步只做一个小推论
2. 每一步必须写出**依据**（用了哪个条件、哪条规则、哪次计算）
3. 推理结束后必须**回代验证**：把结论代回原题，检查是否自洽
4. **如果题目条件不足或有矛盾，必须明确说「这题无解 / 缺少 X 信息」，不许硬凑一个答案**
5. 不许跳步、不许直接跳到答案
6. 中文，600–1200 字"""

#: 六类题型 × 多个种子（每条会展开成具体题）
SEEDS = {
    "多步代入": [
        "甲乙丙三人，只有一人说真话。甲说「乙在说谎」，乙说「丙在说谎」，丙说「甲乙都在说谎」。谁说真话？",
        "三个人排队，小明在小红前面，小刚在小明前面。谁在最后？",
        "四个盒子标着「苹果」「橘子」「混合」「都不是」，但所有标签都贴错了。只允许从一个盒子拿一个水果，怎么判断每个盒子里是什么？",
        "甲的年龄是乙的两倍，乙比丙大 3 岁，三人年龄和 33。各多少岁？",
        "五个人比赛名次，A 不是第一，B 在 C 之后，D 在 A 之前，E 是最后一名。求完整名次。",
    ],
    "状态追踪": [
        "两根同样长的蜡烛，一根 4 小时烧完，一根 6 小时烧完。同时点燃，几小时后一根的长度是另一根的两倍？",
        "杯子里有水，先倒出三分之一，再倒入剩下的二分之一，最后剩 200 毫升。原来多少？",
        "农夫带狼、羊、白菜过河，船每次只能带一样。怎么全部安全过河？",
        "一个数先加 5 再乘 2 再减 8，结果是 20。原数是多少？",
        "水缸有进水管和出水管，进 3 小时满，出 4 小时空。两管同开，多久满？",
    ],
    "歧义消解": [
        "「张三说李四的书丢了」这句话有几种理解？分别是什么意思？",
        "「咬死了猎人的狗」这句话有几种语法结构？分别什么意思？",
        "「他欠我一千块」里「他」可能指谁？怎么消除歧义？",
        "「我们要学习文件」这句话有几种理解？",
        "「三个学校的老师」是指三个学校还是三个老师？",
    ],
    "递归自指": [
        "「这句话是假的」是真还是假？为什么不能简单回答？",
        "汉诺塔 3 个盘子最少要几步？请给出完整移动序列。",
        "斐波那契数列第 10 项是多少？请用递推一步步算。",
        "一个村里理发师说「我给且只给不自己理发的人理发」。他给自己理发吗？",
        "5 个人两两握手一次，总共握几次手？",
    ],
    "反事实": [
        "如果地球上没有月亮，人类文明会有什么不同？请至少给三个具体影响并说明机理。",
        "为什么热水在某些条件下比冷水先结冰？请给出可能的机制并说明为什么这违反直觉。",
        "如果光速只有现在的百分之一，日常生活会有什么变化？",
        "如果人类不需要睡眠，社会结构会怎么变？",
        "如果没有摩擦力，哪些日常动作会变得不可能？",
    ],
    "矛盾识别": [
        "甲乙丙三人，只有一人说真话。甲说「乙说谎」，乙说「丙说谎」，丙说「甲乙都撒谎」。请判断条件是否自洽。",
        "已知 A 大于 B，B 大于 C，C 大于 A。这个系统有解吗？",
        "一个数既是奇数又是偶数，可能吗？",
        "三句话：①这题有唯一答案 ②这题没有答案 ③①②都是假的。请判断自洽性。",
        "某人说「我从不撒谎」，但随后又说「我刚才撒谎了」。请分析。",
    ],
}

USER_TPL = [
    "请一步步解这道题：{q}",
    "请给出完整推理过程，并验证结论：{q}",
    "请分步分析这道题，注意检查条件是否充分：{q}",
]


def call(key: str, prompt: str, model: str, retries: int = 3) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt}],
        "temperature": 0.8,
        "max_tokens": 2200,
    }).encode()
    for att in range(retries):
        try:
            req = urllib.request.Request(API, data=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503) and att < retries - 1:
                time.sleep(2 ** att * 2)
                continue
            return f"__ERR__HTTP{exc.code}"
        except Exception as exc:
            if att == retries - 1:
                return f"__ERR__{type(exc).__name__}"
            time.sleep(2 ** att)
    return "__ERR__"


MARKS = ["第1步", "第2步", "第3步", "所以", "因为", "验证", "根据", "因此", "结论"]


def quality_ok(a: str) -> tuple[bool, str]:
    if not a or a.startswith("__ERR__"):
        return False, "API"
    n = len(a)
    if n < 500:
        return False, f"短({n})"
    if n > 2600:
        return False, f"长({n})"
    #: 必须有 ≥4 种推理标记
    hit = sum(1 for m in MARKS if m in a)
    if hit < 4:
        return False, f"标记少({hit})"
    #: 必须有验证段
    if "验证" not in a and "回代" not in a and "检验" not in a:
        return False, "无验证"
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=10000)
    ap.add_argument("--budget-yuan", type=float, default=300.0)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/logic_cot_zh.jsonl")
    a = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        print("missing DEEPSEEK_API_KEY")
        return 2

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    chars = 0
    if out.is_file():
        for line in out.open(encoding="utf-8"):
            if line.strip():
                done += 1
                try:
                    chars += len(json.loads(line)["answer"])
                except Exception:
                    pass
        print(f"resume: {done:,} 条已有")

    rng = random.Random(20261105)
    tasks = []
    for _ in range(max(a.target - done, 0)):
        cat = rng.choice(list(SEEDS))
        seed = rng.choice(SEEDS[cat])
        prompt = rng.choice(USER_TPL).format(q=seed)
        if rng.random() < 0.35:
            prompt += f"（难度：{rng.choice(['需要仔细检查条件', '可能有陷阱', '请给反例', '条件可能不足']) }）"
        tasks.append((cat, prompt))

    stat = {"ok": 0, "rej": 0}
    t0 = time.time()
    with out.open("a", encoding="utf-8") as fh, \
         cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(call, key, p, a.model): (c, p) for c, p in tasks}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            cat, prompt = futs[fut]
            ans = fut.result()
            ok, why = quality_ok(ans)
            if not ok:
                stat["rej"] += 1
                continue
            fh.write(json.dumps({"prompt": prompt, "answer": ans,
                                 "tag": f"logic_cot_{cat}", "src": "deepseek"},
                                ensure_ascii=False) + "\n")
            fh.flush()
            stat["ok"] += 1
            chars += len(ans)
            if i % 200 == 0:
                #: 粗估花费：约 1.5 token/字，output ¥8/M
                est = chars * 1.5 / 1e6 * 8
                print(f"  {i}/{len(tasks)} · 收 {stat['ok']} · 拒 {stat['rej']} · "
                      f"已花约 ¥{est:.0f}/{a.budget_yuan:.0f}", flush=True)
                if est >= a.budget_yuan:
                    print("  达到预算上限，停止")
                    break

    tot_chars = sum(len(json.loads(l)["answer"])
                    for l in out.open(encoding="utf-8") if l.strip())
    n = sum(1 for _ in out.open(encoding="utf-8") if _.strip())
    print(f"\n完成：新增 {stat['ok']:,} 条（拒 {stat['rej']}）")
    print(f"合计 {n:,} 条 · {tot_chars/1e6:.1f}M 字 ≈ {tot_chars*1.5/1e6:.1f}M token")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
