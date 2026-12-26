# -*- coding: utf-8 -*-
"""Generate 2000 agent-workflow pairs: task story + structured trace (state/action/tool/obs/next)."""
from __future__ import annotations
import os
import concurrent.futures as cf
import json
import pathlib
import random
import re
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\agent_story_trace")
RND = random.Random(20261208)
SYS = ("你是 AI Agent 的行为训练数据作者。输出必须严谨：故事简述任务，然后给出可执行的结构化步骤。"
       "只输出 JSONL（每行一个 JSON 对象），不要解释。")

TASKS = [
    "打印队列卡住，需要恢复打印", "训练进程 OOM，需要恢复训练", "loss 出现 nan，需要定位",
    "磁盘空间不足，需要清理", "数据里发现近重复文档，需要去重", "评测分数异常偏低，需要排查判分口径",
    "模型下载超时，需要断点续传", "推理服务不响应，需要定位", "配置文件被误改，需要回滚",
    "新语料桶加入训练，需要小权重试跑", "checkpoint 损坏，需要校验", "GPU 利用率低，需要找瓶颈",
    "两个 Agent 同时改同一文件，需要协调", "权限被改成 000，需要恢复", "日志刷屏，需要降噪",
    "网络 403，需要调整请求", "过拟合，需要处理", "评测集泄漏，需要剔除", "端口被占用，需要定位",
    "第三方框架要接入，需要安全审查", "训练吞吐下降，需要 profile", "数据集字段缺失，需要修复",
    "模型输出复读，需要处理", "断点续训 step 不对，需要核对", "多机训练不同步，需要排查",
]
TOOLS = ["ls", "cat", "tail", "grep", "ps", "top", "df", "du", "lsof", "dmesg", "nvidia-smi",
         "python", "pip", "curl", "rsync", "tar", "chmod", "git", "md5sum", "lpstat"]


def call(user, temp=0.6, mt=1200, retries=4):
    body = json.dumps({"model": "deepseek-chat", "temperature": temp, "max_tokens": mt,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": user}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:
            import time
            time.sleep(4 * (i + 1))
    return ""


def parse_trace(text):
    steps = []
    for line in text.splitlines():
        line = line.strip().strip("`").strip()
        if not line.startswith("{"):
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        if not isinstance(o, dict):
            continue
        if not all(k in o for k in ("state", "action")):
            continue
        steps.append(o)
    return steps


def gen(idx):
    task = RND.choice(TASKS)
    tool = RND.choice(TOOLS)
    user = (f"任务场景：{task}（可用工具如 {tool} 等）。\n"
            "写一条训练样本，包含：\n"
            "1) story：150–250 字的中文任务叙事（口语、具体，包含故障现象和线索）；\n"
            "2) trace：4–6 行 JSONL，每行一个步骤对象，字段固定为 "
            "state（当时观察到的状态）、action（动作）、tool（工具名，可选 null）、obs（结果）、next（下一步意图）；\n"
            "只输出两段：先一行以 'STORY: ' 开头，后面每行一个 JSON。不要其他解释。")
    raw = call(user)
    story = ""
    m = re.search(r"STORY[:：]\s*(.+)", raw)
    if m:
        story = m.group(1).strip()
    steps = parse_trace(raw)
    if len(steps) < 3:
        return None
    story = story or f"任务：{task}"
    return {"id": idx, "task": task, "story": story, "trace": steps}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(gen, i) for i in range(2000)]
        for k, f in enumerate(cf.as_completed(futs), 1):
            try:
                r = f.result()
            except Exception:
                continue
            if not r:
                continue
            rows.append(r)
            if len(rows) % 100 == 0:
                print(len(rows), "ok", flush=True)
                with open(OUT / "agent_story_trace.jsonl", "w", encoding="utf-8") as fh:
                    for x in rows:
                        fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(OUT / "agent_story_trace.jsonl", "w", encoding="utf-8") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("TOTAL", len(rows), "chars", sum(len(r["story"]) + sum(len(json.dumps(s, ensure_ascii=False)) for s in r["trace"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
