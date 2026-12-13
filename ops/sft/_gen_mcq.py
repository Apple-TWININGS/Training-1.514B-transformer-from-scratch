# -*- coding: utf-8 -*-
"""生成选择题（MCQ）格式 SFT 数据：题干 + A/B/C/D，答案只输出字母。

用法：python ops/sft/_gen_mcq.py --out mcq_2k.jsonl --n 2000 --workers 8
"""
from __future__ import annotations
import argparse, json, pathlib, random, re, urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = pathlib.Path(".cache/_ds_key.txt").read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
SYS = ("你是考试出题人。按给定学科出一组中文四选一选择题，每题必须事实正确、只有一个正确选项、选项互斥。"
       "严格输出 JSON 数组，每个元素形如 "
       '{"q":"题干","options":["A选项","B选项","C选项","D选项"],"answer":"A"}')
TOPICS = ["中国古代史", "中国近代史", "世界史", "地理", "物理", "化学", "生物", "数学",
          "计算机基础", "法律常识", "经济学基础", "管理学", "心理学", "教育学", "医学常识",
          "环境科学", "天文", "文学", "语言学", "艺术史", "体育", "金融常识", "统计学", "逻辑推理"]


def call(sys_prompt, payload, temp=0.8):
    body = {"model": "deepseek-chat", "temperature": temp,
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": payload}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    return json.loads(urllib.request.urlopen(req, timeout=180).read().decode())["choices"][0]["message"]["content"]


PROMPT = ("请就「{topic}」出 {k} 道中文四选一选择题，难度中等，题干清晰，选项互斥，"
          "输出 JSON 数组（每题：q, options[4], answer 为 A/B/C/D）。不要输出任何解释。")
FMT = ("你是格式检查员。检查下面题目是否满足：四选项、只有一个正确答案且 answer 正确。"
       "只输出 valid 或 invalid。")


def one_batch(args):
    topic, k = args
    try:
        txt = call(SYS, PROMPT.format(topic=topic, k=k), 0.85)
        m = re.search(r"\[.*\]", txt, re.S)
        arr = json.loads(m.group(0))
    except Exception:
        return []
    out = []
    for it in arr:
        try:
            q, opts, ans = it["q"], it["options"], str(it["answer"]).strip().upper()[0]
            if len(opts) != 4 or ans not in "ABCD" or len(str(q)) < 8:
                continue
            ans_text = opts["ABCD".index(ans)]
            prompt = (f"题目：{q}\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
                      "请只回答正确选项的字母（A/B/C/D）。")
            out.append({"prompt": prompt, "answer": ans, "tag": "mcq"})
        except Exception:
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    need = (a.n + 9) // 10
    jobs = [(TOPICS[i % len(TOPICS)], 10) for i in range(need)]
    out = pathlib.Path(a.out)
    kept = 0
    with out.open("w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for items in ex.map(one_batch, jobs):
            for it in items:
                if kept >= a.n:
                    break
                f.write(json.dumps(it, ensure_ascii=False) + "\n"); kept += 1
            if kept >= a.n:
                break
    print("mcq:", kept, "->", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
