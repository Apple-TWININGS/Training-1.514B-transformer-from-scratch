"""补齐长生成实验的 E（中性基线）一组，并汇总三组结果。

A/B 已跑完（见 longgen_repeat.json 若存在），这里只补 E，然后打印汇总表。
"""
from __future__ import annotations

import json
import pathlib
import re
import urllib.request

PAGE = "http://127.0.0.1:8765/ask"
ARM = "M500L_S12"
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\longgen_repeat.json")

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
    lo, hi, best = 4, min(120, max(5, len(t) // 2)), 0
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
    if OUT.exists():
        try:
            res = json.loads(OUT.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            res = {}
    print(f"已有条件: {list(res)}")
    if "E 中性" not in res:
        print("补跑 E 中性…", flush=True)
        r = ask(E)
        txt = r.get("text") or ""
        m = metrics(txt)
        print(f"  {r.get('n_tokens')} token · {r.get('total_s',0):.0f}s · {m}", flush=True)
        print("  " + txt.replace("\n", "\n  ")[:300], flush=True)
        res["E 中性"] = {"tokens": r.get("n_tokens"), "stop": r.get("stop_why"),
                         "sec": round(r.get("total_s") or 0, 1), **m, "text": txt}
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n=== 长生成汇总（目标 200 token）===")
    print(f"  {'条件':16s}{'token':>6s}{'字符':>6s}{'唯一8g':>8s}{'唯一16g':>8s}{'最长重复':>9s}")
    for k, v in res.items():
        print(f"  {k:16s}{v.get('tokens',0):>6d}{v.get('chars',0):>6d}"
              f"{v.get('uniq8',0):>8.3f}{v.get('uniq16',0):>8.3f}{v.get('longest_repeat',0):>9d}")


if __name__ == "__main__":
    main()
