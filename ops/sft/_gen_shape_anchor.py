"""生成「形态锚点」SFT 数据——治三类毛病。

为什么要这批
------------
现状实测（M500L_S16）：
  · 让它写代码，它不写
  · 「介绍/解释 XXX」答得很短
  · 「写一封信/故事」也短
根因：prompt 大多没写长度要求，模型就默认短（p50 333 字）。

四类锚点
--------
① 代码类  1,500  明确要代码 → 答案必须是完整可运行代码（含注释、使用示例）
② 解释类  2,000  「介绍/解释/说明 X」→ 800–1500 字
③ 创作类  1,500  「写封信/故事/文章」→ 1,000–3,000 字
④ 对照类    500  同一主题两种问法（一句话 vs 详细说）→ 教它按问法调整长度
总计      5,500  约 6.6M token ≈ ¥53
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

#: ── ① 代码类 ──
CODE_SYS = """你是资深工程师。按用户要求**只输出代码**（可以带简短说明），要求：
1. 代码完整可运行，不要省略（用 # ... 省略部分必须说明）
2. 关键逻辑加中文注释
3. 末尾给一个使用示例
4. 用 ``` 包裹代码块
5. 不要输出"我无法"之类的话"""

CODE_TASKS = [
    "用 Python 写一个函数，输入一个列表，返回其中第 k 大的元素（不用排序）",
    "用 Python 实现 LRU 缓存，支持 get 和 put，O(1) 复杂度",
    "写一个 Python 脚本，扫描目录下所有 CSV，统计每列的空值率并输出表格",
    "用 Python 实现一个简单的生产者-消费者队列，支持多线程",
    "写一个 SQL 查询：找出每个部门工资第二高的员工",
    "用 Python 解析一个 JSON 文件，把嵌套结构扁平化成 key.path 形式",
    "写一个 Python 装饰器，统计函数执行时间和调用次数",
    "用 Python 实现二叉树的前序、中序、后序遍历（递归+迭代）",
    "写一个 bash 脚本，监控目录变化并自动备份到指定位置",
    "用 Python 实现一个简易的 HTTP 服务器，支持静态文件",
    "写一个 Python 函数，判断两个字符串是否为变位词（忽略大小写和空格）",
    "用 Python 实现归并排序，并分析时间复杂度",
    "写一个正则表达式，提取文本中所有中国大陆手机号",
    "用 Python 实现一个带超时重试的 HTTP 请求函数",
    "写一个 Python 类，实现简单的栈，支持 push/pop/peek/isEmpty",
    "用 Python 写一个函数，把 Excel 的多个 sheet 合并成一个",
    "写一个 Python 脚本，批量重命名文件（按修改时间加序号）",
    "用 Python 实现冒泡排序和快速排序，比较两者性能",
    "写一个 Python 函数，计算两个日期之间的工作日天数（排除周末和节假日）",
    "用 Python 实现一个简单的任务调度器，支持延迟执行和周期执行",
]

#: ── ② 解释类 ──
EXPLAIN_SYS = """你是擅长把复杂概念讲清楚的老师。要求：
1. **800–1500 字**，不许短
2. 先给一句话定义，再展开
3. 用具体例子说明，不要只讲抽象概念
4. 如果要类比，类比要准确
5. 结尾点出「常见的误解」或「容易混淆的点」"""

EXPLAIN_TOPICS = [
    "什么是 CAP 定理，为什么分布式系统只能三选二",
    "解释什么是技术债，它和普通债务有什么异同",
    "什么是 Transformer 的注意力机制",
    "解释一下什么是通货膨胀，它对普通人有什么影响",
    "什么是「第一性原理」思维，怎么用它做决策",
    "解释什么是规模效应，为什么有些行业有天然垄断",
    "什么是 SSR（服务端渲染），和 CSR 有什么区别",
    "解释一下什么是复利，为什么它被称为世界第八大奇迹",
    "什么是「沉没成本」，为什么人明知亏了还继续投入",
    "解释一下数据库的索引原理，为什么它能加速查询",
    "什么是「帕累托法则」（80/20 法则），它在管理中的应用",
    "解释一下什么是区块链，它真正解决了什么问题",
    "什么是「路径依赖」，举三个历史例子",
    "解释一下什么是 DevOps，它解决了什么矛盾",
    "什么是「锚定效应」，它在商务谈判中怎么影响判断",
    "解释一下什么是「边际效用递减」",
    "什么是印尼的「本地含量要求」（TKDN），对中资企业有什么影响",
    "解释一下什么是「离岸公司」，为什么跨国企业要用它",
    "什么是「财务杠杆」，什么时候用杠杆是危险的",
    "解释一下不锈钢的「304」和「316」有什么区别，各用在哪",
    "什么是「汇率敞口」，企业怎么对冲",
    "解释一下什么是「碳关税」（CBAM），对钢铁出口的影响",
    "什么是「三元悖论」（不可能三角）",
    "解释一下什么是「囚徒困境」，举一个现实商业例子",
    "什么是「回归测试」，为什么它重要",
]

#: ── ③ 创作类 ──
CREATE_SYS = """你是中文写作高手。要求：
1. **严格满足用户给的字数要求**（不少于就不许少）
2. 有具体细节，不要空泛抒情
3. 结构完整：有开头、展开、收尾
4. 语言要像人写的，不要「首先其次最后」这种模板腔"""

CREATE_TASKS = [
    ("写一封信", "写给三年后的自己", "800–1200 字"),
    ("写一封信", "写给刚入职的应届生，讲讲职场里没人明说的规则", "1000–1500 字"),
    ("写一封信", "写给一位多年未见的老朋友，解释当年为什么不辞而别", "1000–1500 字"),
    ("写一封信", "以印尼项目部中国员工的身份，写给在国内的家人", "800–1200 字"),
    ("写一篇故事", "一个 AI 第一次说谎的那天", "1500–2500 字"),
    ("写一篇故事", "一个巡检工在雅加达最后一个夜班", "1500–2500 字"),
    ("写一篇故事", "一个程序员发现自己的代码在替自己写代码", "1500–2500 字"),
    ("写一篇故事", "两个人在机场错过彼此的三次", "1500–2500 字"),
    ("写一篇故事", "一个从不出错的审计员，那一次故意放过了", "1500–2500 字"),
    ("写一篇文章", "论「无聊」的价值", "1200–2000 字"),
    ("写一篇文章", "为什么我们读不下去长文了", "1200–2000 字"),
    ("写一篇文章", "在不锈钢厂待了三个月，我理解的「工业」", "1200–2000 字"),
    ("写一篇散文", "南宁的雨季", "800–1500 字"),
    ("写一篇散文", "机柜风扇的声音", "800–1500 字"),
]

#: ── ④ 对照类 ──
PAIR_TOPICS = [
    "苏轼", "资本主义", "深度学习", "不锈钢冶炼", "复利效应", "印尼迁都",
    "量子纠缠", "供应链金融", "鲁迅", "帕累托法则",
]


def call(key: str, sys_p: str, user_p: str, model: str, max_tok: int = 3500) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": sys_p},
                     {"role": "user", "content": user_p}],
        "temperature": 0.8, "max_tokens": max_tok,
    }).encode()
    for att in range(3):
        try:
            req = urllib.request.Request(API, data=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503) and att < 2:
                time.sleep(2 ** att * 2)
                continue
            return f"__ERR__HTTP{exc.code}"
        except Exception as exc:
            if att == 2:
                return f"__ERR__{type(exc).__name__}"
            time.sleep(2 ** att)
    return "__ERR__"


def ok_code(a: str) -> tuple[bool, str]:
    if not a or a.startswith("__ERR__"):
        return False, "api"
    if "```" not in a:
        return False, "无代码块"
    if len(a) < 400:
        return False, f"short({len(a)})"
    return True, ""


def ok_long(a: str, lo: int) -> tuple[bool, str]:
    if not a or a.startswith("__ERR__"):
        return False, "api"
    if len(a) < lo:
        return False, f"short({len(a)}<{lo})"
    if len(a) > 6000:
        return False, f"too_long({len(a)})"
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/autodl-tmp/sft/shape_anchor.jsonl")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--budget-yuan", type=float, default=80.0)
    a = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        print("missing DEEPSEEK_API_KEY")
        return 2

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261105)

    tasks: list[tuple[str, str, str, str, int]] = []   #: tag, sys, prompt, _, min_len

    #: ① 代码 1500（20 题 × 75 变体，加场景扰动）
    for _ in range(1500):
        t = rng.choice(CODE_TASKS)
        v = rng.choice(["", "，要求时间复杂度尽量低", "，要有异常处理",
                        "，附带单元测试", "，注释要详细"])
        tasks.append(("shape_code", CODE_SYS, t + v, "", 400))

    #: ② 解释 2000
    for _ in range(2000):
        t = rng.choice(EXPLAIN_TOPICS)
        tpl = rng.choice(["请详细介绍一下{t}", "解释一下{t}，要讲透",
                          "什么是{t}？请展开说明", "把{t}讲清楚，举例子"])
        tasks.append(("shape_explain", EXPLAIN_SYS, tpl.format(t=t), "", 700))

    #: ③ 创作 1500
    for _ in range(1500):
        kind, topic, ln = rng.choice(CREATE_TASKS)
        lo = int(ln.split("–")[0])
        tasks.append(("shape_create", CREATE_SYS,
                      f"{kind}，主题是「{topic}」，{ln}。", "", lo))

    #: ④ 对照 500（短版 + 长版各 250）
    for _ in range(250):
        t = rng.choice(PAIR_TOPICS)
        tasks.append(("shape_pair_short", "你回答简洁。",
                      f"用一句话说明{t}是什么。", "", 10))
        tasks.append(("shape_pair_long", EXPLAIN_SYS,
                      f"请详细介绍一下{t}，要讲透。", "", 700))

    rng.shuffle(tasks)
    print(f"总任务 {len(tasks)} 条")

    stat = {"ok": 0, "rej": 0}
    chars = 0
    t0 = time.time()
    with out.open("w", encoding="utf-8") as fh, \
         cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(call, key, s, p, a.model): (tag, p, lo)
                for tag, s, p, _, lo in tasks}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            tag, prompt, lo = futs[fut]
            ans = fut.result()
            if tag == "shape_code":
                okk, why = ok_code(ans)
            elif tag == "shape_pair_short":
                okk, why = (True, "") if (0 < len(ans) < 200) else (False, f"len{len(ans)}")
            else:
                okk, why = ok_long(ans, lo)
            if not okk:
                stat["rej"] += 1
                continue
            fh.write(json.dumps({"prompt": prompt, "answer": ans, "tag": tag,
                                 "src": "deepseek_anchor"},
                                ensure_ascii=False) + "\n")
            fh.flush()
            stat["ok"] += 1
            chars += len(ans)
            if i % 300 == 0:
                cost = chars * 1.5 / 1e6 * 8
                print(f"  {i}/{len(tasks)} · 收 {stat['ok']} · 拒 {stat['rej']} · "
                      f"¥{cost:.0f}/{a.budget_yuan:.0f} · "
                      f"{(time.time()-t0)/60:.0f}min", flush=True)
                if cost >= a.budget_yuan:
                    print("  达到预算上限")
                    break

    n = sum(1 for _ in out.open(encoding="utf-8") if _.strip())
    print(f"\n完成：{n:,} 条 · {chars/1e6:.1f}M 字 ≈ {chars*1.5/1e6:.1f}M token")
    print(f"  拒绝 {stat['rej']} · 约 ¥{chars*1.5/1e6*8:.0f}")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
