# -*- coding: utf-8 -*-
"""V8 函数级代码题：批量生成（一次请求 5 题）+ 执行校验。只用 deepseek-flash。"""
import os
import concurrent.futures as cf, json, pathlib, random, re, subprocess, sys, tempfile, time, urllib.request
KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/chat/completions"; MODEL = "deepseek-flash"
OUT = pathlib.Path(".cache/v8gen/code_func.jsonl")
TOPICS = ["字符串处理","列表/字典操作","文件与路径","JSON 解析","日期时间","数值计算","排序与查找","去重与统计",
          "正则提取","CSV/表格","分页与滑窗","校验与转换","简单数据结构","编码解码","日志解析","权限/掩码",
          "文本清洗","配置合并","限流/计数","树/图遍历"]
BATCH = 5
def call(prompt, retries=3):
    body = json.dumps({"model": MODEL, "temperature": 1.0, "max_tokens": 4000,
                       "messages": [{"role":"system","content":"你是资深 Python 工程师，只输出 JSON 数组。"},
                                    {"role":"user","content":prompt}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type":"application/json","Authorization":"Bearer "+KEY})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8","replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:
            time.sleep(2*(i+1))
    return ""
def parse(txt):
    m = re.search(r"\[.*\]", txt, re.S)
    if not m: return []
    try:
        arr = json.loads(m.group(0))
        return arr if isinstance(arr, list) else []
    except Exception: return []
def runnable(code: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)/"t.py"; p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(p)], capture_output=True, timeout=6, text=True)
            return r.returncode == 0
        except Exception: return False
def task(batch_id):
    rnd = random.Random(batch_id)
    topics = [rnd.choice(TOPICS) for _ in range(BATCH)]
    prompt = ("生成 %d 道**函数级 Python 编程题**（主题分别：%s）。每题：\n"
              "1) 题目含函数名、签名、功能说明、2 个输入输出示例；\n"
              "2) 答案必须是完整可执行函数（含 import），末尾加 2 行 assert 自测；\n"
              "3) 不要伪代码、不要解释、不要 markdown 标记。\n"
              '只输出 JSON 数组：[{"prompt":"问：...\\n答：","answer":"def ...\\nassert ..."}, ...]'
              % (BATCH, "、".join(topics)))
    arr = parse(call(prompt))
    good = []
    for d in arr:
        if not isinstance(d, dict): continue
        ans = str(d.get("answer") or "").strip()
        if "def " not in ans or not runnable(ans): continue
        good.append({"prompt": str(d.get("prompt") or "").strip(), "answer": ans, "tag": "code_func"})
    return good
def main(target=2500):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    have = sum(1 for _ in open(OUT, encoding="utf-8")) if OUT.exists() else 0
    print("existing", have, "target", target, flush=True)
    batch_id = 0
    with cf.ThreadPoolExecutor(max_workers=6) as ex, open(OUT, "a", encoding="utf-8") as f:
        while have < target:
            ids = [batch_id + k for k in range(6)]
            batch_id += 6
            for got in ex.map(task, ids):
                for r in got:
                    if have >= target: break
                    f.write(json.dumps(r, ensure_ascii=False) + "\n"); have += 1
                f.flush()
            print("accepted", have, flush=True)
            if batch_id > 4000: break
if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2500)
