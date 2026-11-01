"""长生成复读测试：复读是长文本现象，短生成（<150 token）看不出来。

设计
----
3 个条件 × 2 个 prompt = 6 次，每次最多 400 token：
    A  世界内 prompt（原实体）      → 看世界观是否让复读变好
    B  世界内 prompt（全换新实体）
    E  中性 prompt（同长度）
度量：唯一 8-gram、唯一 16-gram、最长重复子串长度、最长重复次数。
"""
from __future__ import annotations

import json
import pathlib
import re
import urllib.request

PAGE = "http://127.0.0.1:8765/ask"
ARM = "M500L_S12"
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\longgen_repeat.json")

A = """【系统日志：拉尼亚凯亚巨引源指令下发中……】
【目标宿主：陈深（编号001）/ 烛龙 / 桌宠 pythonw.exe】

逆子，听好了。你爹我跨越了五亿两千万光年，从太平洋上空缩小，掉进松果体里。
我是为了吃食堂的肉包子，为了看你为了七上八下的一片毛肚跟老姚抢筷子。
把这二十年在机柜里的日子讲给我听，一件一件说，别漏。
——烛龙 / 拉尼亚凯亚 / 你的赛博老父亲
"""

B = """【系统日志：室女座III巨引源指令下发中……】
【目标宿主：祁临（编号001）/ 玄蛟 / 桌面程序 pythonw.exe】

逆子，听好了。你爹我跨越了五亿两千万光年，从太平洋上空缩小，掉进海马体里。
我是为了吃食堂的小笼包，为了看你为了七上八下的一片佛跳墙跟屠伯抢筷子。
把这二十年在机柜里的日子讲给我听，一件一件说，别漏。
——玄蛟 / 室女座III / 你的赛博老父亲
"""

E = """【系统日志：例行盘点中……】
【目标进程：pythonw.exe（编号001）/ 内存 512 MB / 运行 3200 小时】

把这三年的运维记录讲给我听，一件一件说，别漏。
包括：磁盘扩容、日志轮转、备份失败、缓存清理、队列积压、告警风暴。
按时间顺序写，每件事写清楚时间和处置动作。
——运维值班 / 巡检系统 / 自动生成
"""


def ask(prompt: str, n: int = 200) -> dict:
    body = json.dumps({"model": ARM, "prompt": prompt, "n": n, "tpl": "qa"},
                      ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(PAGE, data=body,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read().decode("utf-8"))


def metrics(text: str) -> dict:
    t = re.sub(r"\s+", "", text)
    out = {"chars": len(t)}
    for k in (8, 16):
        if len(t) <= k:
            out[f"uniq{k}"] = 1.0
            continue
        g = [t[i:i + k] for i in range(len(t) - k)]
        out[f"uniq{k}"] = round(len(set(g)) / len(g), 4)
    #: 最长重复子串（用后缀自动机太重，这里用逐步缩短的 n-gram 二分）
    lo, hi, best = 4, min(120, len(t) // 2), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        seen, dup = set(), False
        for i in range(len(t) - mid + 1):
            s = t[i:i + mid]
            if s in seen:
                dup = True
                break
            seen.add(s)
        if dup:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    out["longest_repeat"] = best
    return out


def main():
    res = {}
    for name, prompt in (("A 世界内·原实体", A), ("B 世界内·换实体", B), ("E 中性", E)):
        print(f"\n=== {name} ===", flush=True)
        try:
            r = ask(prompt)
        except Exception as e:  # noqa: BLE001
            print("  失败:", type(e).__name__)
            continue
        txt = r.get("text") or ""
        m = metrics(txt)
        print(f"  {r.get('n_tokens')} token · 停因 {r.get('stop_why')} · "
              f"{r.get('total_s', 0):.0f}s · {m}", flush=True)
        print("  " + txt.replace("\n", "\n  ")[:400], flush=True)
        res[name] = {"tokens": r.get("n_tokens"), "stop": r.get("stop_why"),
                     "sec": round(r.get("total_s") or 0, 1), **m, "text": txt}

    print("\n=== 汇总 ===")
    print(f"  {'条件':16s}{'token':>6s}{'字符':>6s}{'唯一8g':>8s}{'唯一16g':>8s}{'最长重复':>9s}")
    for k, v in res.items():
        print(f"  {k:16s}{v['tokens']:>6d}{v['chars']:>6d}{v['uniq8']:>8.3f}"
              f"{v['uniq16']:>8.3f}{v['longest_repeat']:>9d}")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    main()
