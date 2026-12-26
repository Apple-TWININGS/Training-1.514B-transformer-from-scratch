# -*- coding: utf-8 -*-
"""V8 数据：函数级代码题（教师生成 + 执行校验）。"""
import os
import concurrent.futures as cf, json, pathlib, random, re, subprocess, sys, tempfile, time, urllib.request
KEY = os.environ.get("DEEPSEEK_API_KEY", ""); URL = "https://api.deepseek.com/chat/completions"; MODEL = "deepseek-flash"
OUT = pathlib.Path(".cache/v8gen/code_func.jsonl")
TOPICS = ["字符串处理","列表/字典操作","文件与路径","JSON 解析","日期时间","数值计算","排序与查找","去重与统计",
          "正则提取","CSV/表格","分页与滑窗","校验与转换","简单数据结构","编码解码","日志解析","权限/掩码",
          "文本清洗","配置合并","限流/计数","树/图遍历"]
def call(prompt, retries=3):
    body = json.dumps({"model": MODEL, "temperature": 0.9, "max_tokens": 1200,
                       "messages": [{"role":"system","content":"你是资深 Python 工程师，只输出 JSON。"},
                                    {"role":"user","content":prompt}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type":"application/json","Authorization":"Bearer "+KEY})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8","replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:
            time.sleep(2*(i+1))
    return ""
def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None
def runnable(code: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)/"t.py"; p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(p)], capture_output=True, timeout=6, text=True)
            return r.returncode == 0
        except Exception:
            return False
def task(i):
    topic = TOPICS[i % len(TOPICS)]
    prompt = (f"生成一道**函数级 Python 编程题**（主题：{topic}）。要求：\n"
              "1) 题目给出函数名、签名、功能说明、2-3 个输入输出示例；\n"
              "2) 答案是一个完整可执行函数（含必要 import），并带 3 行 assert 自测；\n"
              "3) 不要伪代码、不要解释、不要 markdown 代码块标记；\n"
              '输出 JSON：\\{"prompt": "问：...\\\\n答：", "answer": "def ...\\\\nassert ..."}')
    d = parse(call(prompt))
    if not d or "answer" not in d: return None
    ans = d["answer"].strip()
    if "def " not in ans or not runnable(ans): return None
    return {"prompt": d["prompt"].strip(), "answer": ans, "tag": "code_func"}
def main(n=4000):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    have = sum(1 for _ in open(OUT, encoding="utf-8")) if OUT.exists() else 0
    print("existing", have, flush=True)
    with cf.ThreadPoolExecutor(max_workers=8) as ex, open(OUT, "a", encoding="utf-8") as f:
        for i, r in enumerate(ex.map(task, range(have, n)), start=have):
            if r: f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            if (i+1) % 100 == 0: print("done", i+1, flush=True)
if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4000)
