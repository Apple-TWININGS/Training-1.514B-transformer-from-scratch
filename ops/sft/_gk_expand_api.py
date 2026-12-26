import concurrent.futures as cf
import json
import os
import time
import urllib.request

KEY = os.environ["API_KEY"]
BASE = os.environ.get("API_BASE", "https://api.deepseek.com/v1")
MODEL = os.environ.get("API_MODEL", "deepseek-chat")
TASKS = "<HOME>/gk_expand_tasks.jsonl"
OUT = "<HOME>/gk_expand_done.jsonl"

SYS = ("你是中文技术编辑。任务：把给定的「短答案」扩写成 200-300 字、3-5 句的完整介绍。"
       "硬性要求：①保留原答案里的全部事实（名称、数字、年份、型号）不得改动；"
       "②可以补充背景、原理、用途、注意事项，但不得编造具体数字或新的事实；"
       "③不要开场白、不要总结句、不要分点，直接给正文；④中文标点。")


def call(item: dict, tries: int = 3) -> dict:
    user = (f"主题：{item.get('topic')}\n"
            f"原答案：{item.get('a_short')}\n"
            f"目标：{item.get('target')}")
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        "max_tokens": 600, "temperature": 0.4,
    }).encode()
    for i in range(tries):
        try:
            req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {KEY}",
                                                  "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
            txt = d["choices"][0]["message"]["content"].strip()
            return {"id": item["id"], "a_long": txt, "chars": len(txt)}
        except Exception as ex:
            if i == tries - 1:
                return {"id": item["id"], "error": f"{type(ex).__name__}: {ex}"[:200]}
            time.sleep(2 + 2 * i)


def main() -> None:
    tasks = [json.loads(l) for l in open(TASKS, encoding="utf-8") if l.strip()]
    print(f"任务 {len(tasks)} 条", flush=True)
    done, fail = 0, 0
    with open(OUT, "w", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(call, tasks):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            if "error" in res:
                fail += 1
            else:
                done += 1
            if (done + fail) % 25 == 0:
                print(f"  {done+fail}/{len(tasks)} · 成功 {done} · 失败 {fail}", flush=True)
    print(f"完成：成功 {done} · 失败 {fail} → {OUT}", flush=True)


if __name__ == "__main__":
    main()
