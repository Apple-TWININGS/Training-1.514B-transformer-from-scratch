# -*- coding: utf-8 -*-
"""用教师模型（DeepSeek）生成 **Go 代码 SFT**：题面 → 完整 Go 代码。

为什么只补 SFT 不补预训练（写进文档的理由）：
    Go 的预训练量要靠真仓库（Go-Code-Large + starcoderdata go），教师生成的分布太窄；
    但 Go 的**惯用法**（goroutine/channel/context/errgroup/select 超时）用教师补几百条极划算，
    正好打我们 code 考卷里那题 Go（两条腿都是 0/1）。

产出：`docs/doc-index/go_teacher_raw.jsonl`（逐条追加，可断点续跑）
用法：
    python ops/_gen_go_sft.py --n 450 --workers 8
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import pathlib
import random
import re
import threading
import time
import urllib.error
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
OUT = pathlib.Path("docs/doc-index/go_teacher_raw.jsonl")
from tree_sitter_language_pack import get_parser   # noqa: E402

_PARSER = get_parser("go")


def gosyntax_ok(code: str) -> bool:
    """tree-sitter 解析：有 ERROR 节点说明代码被截断/写坏，直接判失败。

    为什么在**生成时**就查：上一轮 251 条里有 132 条语法错（模型输出到一半停了），
    等入库再筛等于白烧 45% 的 token 钱。这里当场重试，代价只有一次调用。
    """
    try:
        return not _PARSER.parse(code.encode()).root_node.has_error
    except Exception:                                  # noqa: BLE001
        return False
LOCK = threading.Lock()

TOPICS = [
    ("并发基础", "起 3 个 goroutine 分别算子任务，用 WaitGroup 汇总结果并返回总和"),
    ("并发限流", "用带缓冲 channel 实现一个并发上限为 5 的工作池，处理 20 个任务"),
    ("超时控制", "用 context.WithTimeout 给一次 HTTP 请求加 2 秒超时，并区分超时与其它错误"),
    ("取消传播", "父 context 取消时，子 goroutine 立即退出并释放资源（含 defer）"),
    ("errgroup", "用 errgroup 并发跑 3 个任务，任一失败即取消其余任务并返回第一个错误"),
    ("select 多路", "用 select 同时监听两个 channel 与 ctx.Done()，谁先到处理谁"),
    ("扇入扇出", "实现 fan-out/fan-in：一个输入 channel 分发给 N 个 worker，再汇聚结果"),
    ("互斥锁", "用 sync.Mutex 保护一个 map 的并发读写，并提供 Get/Set 方法"),
    ("读写锁", "用 sync.RWMutex 实现读多写少的缓存，读不阻塞读"),
    ("原子操作", "用 sync/atomic 实现一个无锁计数器，并在高并发下打印最终值"),
    ("单次执行", "用 sync.Once 保证昂贵的初始化只执行一次（含错误处理）"),
    ("对象池", "用 sync.Pool 复用 []byte 缓冲，减少 GC 压力"),
    ("channel 关闭", "安全地关闭 channel：多个生产者 + 一个消费者，用 WaitGroup 后 close"),
    ("管道模式", "实现 3 级 pipeline（生成数字 → 平方 → 过滤偶数），全部用 channel 串联"),
    ("令牌桶", "用 time.Ticker 实现一个令牌桶限流器，提供 Allow() 方法"),
    ("JSON 编解码", "定义结构体并实现自定义 UnmarshalJSON，兼容时间字符串与时间戳两种格式"),
    ("文件读写", "按行读取一个大文件并统计词频，正确处理 bufio.Scanner 的错误"),
    ("HTTP 服务", "用 net/http 起一个带优雅关闭（signal + Shutdown）的 JSON API"),
    ("中间件", "写一个 http.Handler 中间件：记录耗时并注入 request id 到 context"),
    ("重试退避", "实现带指数退避与 jitter 的重试函数，最多重试 4 次"),
    ("接口与多态", "定义 Shape 接口，实现 Circle/Rectangle，并按面积排序输出"),
    ("泛型", "用泛型写一个 Map/Filter 工具函数，支持任意类型切片"),
    ("错误包装", "用 errors.Is/As 与 %w 包装错误，并在上层分类处理"),
    ("切片技巧", "实现去重、分块、原地反转，注意不共享底层数组的陷阱"),
    ("map 排序", "对 map 按 value 降序排序并稳定输出（相同 value 按 key 升序）"),
    ("时间处理", "解析多种时区的时间字符串，统一转成 UTC 并计算两个时间差的分钟数"),
    ("LRU 缓存", "用 container/list + map 实现线程安全的 LRU 缓存，含容量淘汰"),
    ("生产者消费者", "用无缓冲 channel 实现严格交替打印（生产者一次、消费者一次）"),
    ("信号处理", "监听 SIGINT/SIGTERM，收到后完成收尾工作再退出，第二次信号强制退出"),
    ("基准测试", "给一个字符串拼接函数写 Benchmark，并对比 strings.Builder 版本"),
]
SYSTEM = ("你是资深 Go 工程师。只输出一个 ```go 代码块，代码必须是完整可编译的单元"
          "（单文件可独立 go build 的放 package main；库函数则给 package + 依赖 import）。"
          "要求：Go 1.20+；标识符一律用英文；注释可用中文；代码要能体现 Go 的惯用法；"
          "不要解释、不要输出代码块以外的任何文字。")


def call(prompt: str) -> str:
    body = json.dumps({"model": MODEL, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt}], "temperature": 0.7, "max_tokens": 4000}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=150) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]


def extract(text: str) -> str:
    #: ⚠️ 语言标记可能写成 ```go / ```Go / ```golang，甚至不带标记 —— 大小写和空格都得容忍。
    #: 第一版只认 ````go\n`，模型写成 ````Go` 时就整段落到"太短"分支，450 条只存下 28 条。
    m = re.search(r"```[ \t]*(?:go|golang)?[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip("\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=450)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if OUT.is_file():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            try:
                have.add(json.loads(line)["q"])
            except Exception:                       # noqa: BLE001
                continue

    #: 每个主题生成若干变体（题面加随机约束，避免 30 个模板 30 份复制品）
    variants = ["", "要求处理错误。", "要求并发安全。", "要求有单元测试思路。",
                "要求不用第三方库。", "要求写清楚边界情况。"]
    jobs = []
    for topic, desc in TOPICS:
        for i in range(max(1, a.n // len(TOPICS))):
            v = variants[i % len(variants)]
            jobs.append(f"{topic}：{desc}。{v}".strip())
    random.shuffle(jobs)
    jobs = [j for j in jobs if j not in have]

    def work(q: str) -> None:
        for attempt in range(3):
            try:
                code = extract(call(q))
                if len(code) < 80:
                    raise ValueError("太短")
                if not gosyntax_ok(code):
                    raise ValueError("语法不完整")
                with LOCK, OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"q": q, "code": code,
                                        "h": hashlib.md5(code.encode()).hexdigest()},
                                       ensure_ascii=False) + "\n")
                print(f"✓ {q[:46]}… {len(code)} 字符", flush=True)
                return
            except Exception as exc:                # noqa: BLE001
                print(f"✗ 重试 {attempt+1}: {type(exc).__name__} {str(exc)[:70]}", flush=True)
                time.sleep(3 + attempt * 5)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, jobs))
    print(f"\n完成：本次 {len(jobs)} 个任务 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
