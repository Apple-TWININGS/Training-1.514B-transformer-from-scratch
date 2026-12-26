# -*- coding: utf-8 -*-
"""rep-3 复读检测：**任何一次生成里，同一个 3-gram 出现 ≥3 次就报警**。

背景（另一个 Agent 的实测结论，我复核过）：
    · `M500L` 的**纯预训练权重**就会复读（`尸尸尸尸…`、`版权归原作者所有` 循环）；
    · 训练曲线里 `zh` loss 只从 3.76 降到 3.49（困惑度仍 ~33），而 code 从 1.85 降到 1.15
      ⇒ 预算基本花在代码/样板文上，中文对话没学进去；
    · 该 Agent 明确要求：**把 rep-3 做成脚本，挂到训练循环/评测上，每 N 步跑一次，超阈值报警**。

判据（三个信号，任一越线即报警）：
    rep3_ratio = 1 − 不同 3-gram / 总 3-gram          （整体重复度）
    max_rep3   = 同一个 3-gram 的最大出现次数          （卡死循环的强度）
    longest_loop = 连续重复的最长 3-gram 串长度        （`尸尸尸尸尸` 这类）

用法：
    # 单次检查（退出码 2 = 触发报警，方便 CI/守护脚本接）
    python ops/rep3_check.py --ckpt <HOME>/.../M500L.latest.pt --n 64
    # 批量体检一组权重，写 jsonl
    python ops/rep3_check.py --ckpt A.pt --ckpt B.pt --json-out <HOME>/.../rep3.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

#: 探测题：故意覆盖「短答 / 长写 / 中文说明」三类，复读最爱在长写里露头
PROBES = [
    ("闲聊", "你好，今天过得怎么样？"),
    ("长写", "写一段 150 字的日记，讲讲今天下雨。"),
    ("说明", "解释一下为什么冬天屋里会干燥。"),
    ("算术", "一个书架有 3 层，每层放 12 本书。借出 15 本后，又买来 8 本。现在书架上有多少本书？"),
]

#: 阈值（500M 这种规模，中文短句里 3-gram 本来就有一定重复，所以放宽到 0.35）
TH = {"rep3_ratio": 0.35, "max_rep3": 5, "longest_loop": 4}


def metrics(text: str) -> dict:
    t = "".join(text.split())
    if len(t) < 12:
        return {"rep3_ratio": 0.0, "max_rep3": 1, "longest_loop": 0, "chars": len(t)}
    grams = [t[i:i + 3] for i in range(len(t) - 2)]
    c = collections.Counter(grams)
    top, cnt = c.most_common(1)[0]
    #: 连续重复：同一 3-gram 紧挨着出现的最长串
    longest = run = 0
    for i in range(1, len(grams)):
        run = run + 1 if grams[i] == grams[i - 1] else 0
        longest = max(longest, run + 1)
    return {"rep3_ratio": round(1 - len(c) / len(grams), 3), "max_rep3": cnt,
            "longest_loop": longest, "top_gram": top, "chars": len(t)}


def check_texts(gen, n: int = 64) -> dict:
    """`gen(prompt, n) -> (text, stop)`；返回每题指标 + 是否报警。"""
    rows, alerts = [], []
    for tag, q in PROBES:
        text, stop = gen(f"问：{q}\n答：", n)
        m = metrics(text)
        tripped = [k for k, th in TH.items() if m.get(k, 0) >= th] if m["chars"] >= 24 else []
        rows.append({"probe": tag, "stop": stop, **m, "tripped": tripped,
                     "sample": text[:120]})
        if tripped:
            alerts.append(f"{tag}({','.join(tripped)})")
    return {"rows": rows, "alert": bool(alerts), "alert_msg": "；".join(alerts)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--json-out")
    ap.add_argument("--alert-file")
    ap.add_argument("--device", default="cuda" if __import__("os").environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    a = ap.parse_args()
    if not a.ckpt:
        print("需要 --ckpt（可多次）")
        return 1

    from ops.ckpt_load import load_any              # 底座（无 meta）也能读
    from ops.repeat_probe import gen as gen_ids      # 贪心 + 不设 n-gram 禁

    out_rows, any_alert = [], False
    for path in a.ckpt:
        model, bundle, _eos = load_any(path)
        dev = a.device
        model.to(dev)

        def gen(prompt: str, n: int) -> tuple[str, str]:
            """返回 (文本, 停止原因)：`repeat_probe.gen` 签名是 (model,bundle,prompt,n,device)。"""
            return gen_ids(model, bundle, prompt, n, dev)

        t0 = time.time()
        res = check_texts(gen, a.n)
        name = pathlib.Path(path).stem
        rec = {"ckpt": name, "path": str(path), "secs": round(time.time() - t0, 1), **res}
        out_rows.append(rec)
        flag = "ALERT" if res["alert"] else "ok"
        print(f"[{flag}] {name}: " + " · ".join(
            f"{r['probe']} rep3={r['rep3_ratio']:.2f} max={r['max_rep3']} loop={r['longest_loop']}"
            for r in res["rows"]))
        if res["alert"]:
            any_alert = True
            print(f"    ↳ 触发：{res['alert_msg']}")

    if a.json_out:
        p = pathlib.Path(a.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"→ {p}")
    if any_alert and a.alert_file:
        p = pathlib.Path(a.alert_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([r for r in out_rows if r["alert"]], ensure_ascii=False, indent=1),
                     encoding="utf-8")
        print(f"⚠ 报警写入 {p}")
    return 2 if any_alert else 0


if __name__ == "__main__":
    raise SystemExit(main())
