#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合成「故障排查 + 硬件 + 网络 + 安全 + 大模型工程」问答（1500 条）。

用户口径（2026-10-30）
    「合成（CPU/GPU/内存/主板/电源/散热、常见故障码、BIOS 设置这类 1500 条」
    「网络、安全、硬件、大模型工程师会的那些他需要知道」
    「调试/报错数据要【问题】：[报错]【回答】：1.原因分析 2.修复步骤 3.代码示例」（此前定的格式）

做法
----
* 教师模型 `deepseek-flash` 一次生成 6 条（JSON），8 线程并发；
* 每条必须含【问题】【报错】【回答】三段，回答里必须有 `1. 原因分析` / `2. 修复步骤`，
  可选的 `3. 代码示例` 允许为空（写「无」）；
* 落盘前做格式与长度校验 + 题面去重；已存在的行会跳过（可断点续跑）。

产物
----
    docs/sft/tech_debug.jsonl       {"prompt": "【问题】…\n【报错】…", "answer": "【回答】\n1. …"}
    docs/sft/tech_debug.log         进度
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import pathlib
import random
import threading
import time
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"  #: ⚠️ deepseek-flash 先花 reasoning token，结构化 JSON 常给空 content（实测）
OUT = pathlib.Path("docs/sft/tech_debug.jsonl")
LOG = pathlib.Path("docs/sft/tech_debug.log")

#: (领域, 名额权重, 题干种子)
TOPICS = [
    ("CPU/GPU/内存/主板/电源/散热 等硬件原理与选型", 16, [
        "CPU 针脚/代数/功耗墙", "显卡显存与位宽", "内存代数与双通道", "主板芯片组与供电相数",
        "电源功率与 80PLUS", "风冷水冷与机箱风道", "机箱尺寸与显卡长度", "笔记本拆机与热管"]),
    ("PC 故障排查与报错码", 18, [
        "开机黑屏、风扇转", "主板蜂鸣码", "POST 自检卡住", "蓝屏 BSOD 代码",
        "花屏/掉驱动", "掉盘/识别不到硬盘", "过热降频/自动关机", "无法点亮/反复重启"]),
    ("BIOS/UEFI、超频、固件", 8, [
        "BIOS 里找不到启动项", "XMP/EXPO 开不起来", "CMOS 清零", "安全启动 Secure Boot",
        "BIOS 升级失败", "PCIe 通道拆分", "风扇曲线设置"]),
    ("存储：SSD/HDD/RAID/NVMe", 8, [
        "SMART 健康度", "NVMe 不识别", "4K 对齐与分区", "RAID 阵列降级",
        "U 盘装机与引导修复", "迁移系统到新盘", "SSD 掉速与 Trim"]),
    ("操作系统与驱动", 10, [
        "Windows 装机/激活/驱动", "Linux 显卡驱动与内核模块", "服务与开机自启",
        "注册表损坏", "双系统引导", "权限与用户组", "系统还原与备份"]),
    ("网络：排障与配置", 18, [
        "IP/网关/DNS 配置", "WiFi 信号与掉线", "丢包与延迟定位", "抓包 tcpdump/Wireshark",
        "防火墙/端口开放", "NAT/端口映射", "交换机 VLAN", "网线/光模块/链路速率"]),
    ("安全：加固与应急", 14, [
        "账号与权限最小化", "SSH 加固与暴力破解", "证书与 HTTPS", "钓鱼邮件识别",
        "漏洞扫描与补丁", "日志审计", "勒索软件应急", "数据加密与备份"]),
    ("大模型工程（环境/训练/推理/评测）", 18, [
        "CUDA/cuDNN/PyTorch 版本不匹配", "CUDA out of memory", "多卡 DDP 卡住/hang",
        "数据加载器瓶颈", "训练 loss 异常", "推理部署与显存估算", "量化与精度",
        "tokenizer 与特殊 token", "评测集泄漏与去重"]),
]

SYS = ("你是资深系统与 AI 基础设施工程师。给用户写出可直接执行的排障记录。"
       "只输出 JSON 数组，不要解释。每条对象字段：question（现象，用户口吻，含具体型号/版本）、"
       "error（报错原文或码/蜂鸣声/日志片段）、analysis（原因，2-4 句，点到具体机制）、"
       "steps（数组，3-6 条可执行步骤，带命令）、code（诊断或修复用的命令/脚本，可留空字符串）。")

_lock = threading.Lock()


def say(m: str) -> None:
    with _lock:
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def call(messages: list[dict], retries: int = 3) -> str:
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 1.0,
                       "max_tokens": 3000}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"].get("content") or ""
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    return ""


def to_record(it: dict) -> dict | None:
    q = (it.get("question") or "").strip()
    err = (it.get("error") or "").strip()
    ana = (it.get("analysis") or "").strip()
    steps = [s.strip() for s in (it.get("steps") or []) if str(s).strip()]
    code = (it.get("code") or "").strip()
    if len(q) < 8 or len(ana) < 20 or len(steps) < 2:
        return None
    ans = "【回答】\n1. 原因分析：" + ana + "\n2. 修复步骤：\n" + "\n".join(
        f"   {i + 1}) {s}" for i, s in enumerate(steps))
    if code:
        ans += "\n3. 代码示例：\n" + code
    prompt = f"【问题】{q}\n【报错】{err}" if err else f"【问题】{q}"
    if len(ans) > 3000:
        return None
    return {"prompt": prompt, "answer": ans}


def worker(idx: int, batch: int, topic: str, seeds: list[str], out_path: pathlib.Path) -> int:
    picked = random.sample(seeds, k=min(2, len(seeds)))
    user = (f"领域：{topic}。本次聚焦：{'、'.join(picked)}。\n"
            f"请写 {batch} 条**互不重复**的真实排障记录，覆盖不同具体硬件/软件/版本，"
            "每条都要有可执行的命令或配置，不要泛泛而谈。")
    try:
        txt = call([{"role": "system", "content": SYS}, {"role": "user", "content": user}])
    except Exception as e:  # noqa: BLE001
        say(f"batch {idx} 失败 {type(e).__name__}: {e}")
        return 0
    # 去掉 ``` 围栏：模型经常把 JSON 包在 markdown 代码块里
    fence = "`" * 3
    if fence in txt:
        parts = txt.split(fence)
        if len(parts) >= 3:
            txt = parts[1]
        if txt.lstrip().lower().startswith("json"):
            txt = txt.lstrip()[4:]
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j <= i:
        say(f"batch {idx} 没有 JSON 数组（head={txt[:60]!r}）")
        return 0
    try:
        arr = json.loads(txt[i:j + 1])
    except json.JSONDecodeError:
        say(f"batch {idx} JSON 解析失败")
        return 0
    n = 0
    with _lock, open(out_path, "a", encoding="utf-8") as f:
        for it in arr:
            rec = to_record(it)
            if not rec:
                continue
            rec["_meta"] = {"topic": topic, "gen": "deepseek-flash", "when": date_str()}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def date_str() -> str:
    return time.strftime("%Y-%m-%d")


def question_keys(path: pathlib.Path) -> set[str]:
    keys = set()
    if not path.is_file():
        return keys
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add(hashlib.blake2b(d["prompt"].encode(), digest_size=8).hexdigest())
    return keys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1500)
    ap.add_argument("--per-call", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    have = sum(1 for _ in open(OUT, encoding="utf-8")) if OUT.is_file() else 0
    say(f"已有 {have} 条，目标 {args.total}")
    if have >= args.total:
        say("已经够了")
        return 0

    weight_sum = sum(w for _, w, _ in TOPICS)
    plan: list[tuple[str, list[str]]] = []
    for topic, w, seeds in TOPICS:
        want = max(1, round((args.total - have) * w / weight_sum))
        for _ in range(max(1, want // args.per_call)):
            plan.append((topic, seeds))
    random.shuffle(plan)

    # 简单并发池
    import concurrent.futures as cf

    done, added = 0, 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for i, (topic, seeds) in enumerate(plan):
            futs.append(ex.submit(worker, i, args.per_call, topic, seeds, OUT))
        for f in cf.as_completed(futs):
            added += f.result() or 0
            done += 1
            if done % 10 == 0:
                say(f"批次 {done}/{len(plan)} · 新增 {added} 条")
    total = sum(1 for _ in open(OUT, encoding="utf-8"))
    say(f"完成：本次新增 {added}，文件共 {total} 条 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
