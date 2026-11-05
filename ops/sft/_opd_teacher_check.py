"""抽检 DeepSeek 在我们 contract 题上的答案质量——决定 OPD 值不值得投 ¥800。

为什么必须先抽检
----------------
OPD 的原理是「学生答错 → 教师修正 → 训回去」。如果教师本身在**我们的业务场景**
（印尼冶炼、跨境合同、中文法务）上答得不对，那 OPD 会教模型「看起来专业但业务上错」
的答案——比不训更糟。

抽检设计
--------
· 取 bench_100_v1 的 contract 20 题（这是我们的真实考题，有 gold 标准答案）
· 让 DeepSeek 答，人工对照 gold 判「是否业务上正确」
· 通过线：与 gold 的 culprit/risk 集合有实质重叠 ≥ 60%
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.request

API = "https://api.deepseek.com/chat/completions"
BENCH = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\bench\bench_100_v1.json")
OUT = pathlib.Path(r"D:\_work\_opd_check_contract.json")

SYS = ("你是中资企业印尼冶炼项目的法务与商务顾问。回答要求：\n"
       "1. 分步分析，用 ①②③ 编号\n"
       "2. 每步点明依据（合同条款/法规名称+条号，或商业常识）\n"
       "3. 明确列出风险点，按严重程度排序\n"
       "4. 信息不足时说明缺什么，不要编造\n"
       "5. 最后以「结论：」开头给一句明确结论\n"
       "6. 全文中文，400–1000 字")


def call(key: str, q: str, model: str = "deepseek-chat") -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": q}],
        "temperature": 0.3, "max_tokens": 1600,
    }).encode()
    for att in range(3):
        try:
            req = urllib.request.Request(API, data=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=180) as r:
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


def main() -> int:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        print("缺 DEEPSEEK_API_KEY")
        return 2
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    items = bench["contract"]
    print(f"contract {len(items)} 题 · 让 DeepSeek 作答\n")

    res = []
    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(call, key, it["q"]): it for it in items}
        for i, f in enumerate(cf.as_completed(futs), 1):
            it = futs[f]
            ans = f.result()
            gold = it.get("gold") or []
            #: 粗判：答案里提到的 culprit/risk 是否覆盖 gold
            hit = 0
            for g in gold:
                if isinstance(g, dict):
                    for k in ("culprit", "risk", "level"):
                        v = str(g.get(k) or "")
                        if v and v[:6] in ans:
                            hit += 0.34
                            break
                elif str(g)[:8] in ans:
                    hit += 1
            res.append({"id": it["id"], "q": it["q"], "gold": gold,
                        "deepseek": ans, "coverage_hint": round(hit / max(len(gold), 1), 2)})
            if i % 5 == 0:
                print(f"  {i}/{len(items)}", flush=True)

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {OUT}")
    print(f"粗略覆盖率（仅关键词，供参考）："
          f"{sum(r['coverage_hint'] for r in res)/len(res)*100:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
