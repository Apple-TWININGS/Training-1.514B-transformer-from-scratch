"""小学常识测评的尺子 —— 与 `_eval_sft250m.py` **同一套解码与判据**，只换题库。

## 为什么要单独一个尺子

`_eval_sft250m.py` 的题库是写死的（考卷/课本/气质/算术…），而这一轮要问的是
**「普通人会问的常识题，模型缺哪块」**。所以题库外置成 `school_exam.jsonl`，
但解码参数、判据写法、分词器解析**全部复用**，保证和已有各轮的分数可比：

    · 贪心、硬禁 3-gram、遇 EOS 停        ← 与 exam*.json 完全一致
    · 判据 `any(must[i] in out)`，大小写不敏感   ← 大小写不敏感是英语题必须的
    · `must` 是 **OR** 不是 AND（项目为这条栽过 7 分）

## 对照 / 留出分开报

`ctrl=1` 的 21 道是**语料里已同题面教过**的。它们的作用不是找空缺，是**验尺子**：
如果模型连这 21 道都答不上，那问题在尺子或载入，不在模型 —— 先别急着做结论。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time

REPO = pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import torch  # noqa: E402
from research import posttrain as PT  # noqa: E402
from research.sample import resolve_tokenizer  # noqa: E402

_spec = importlib.util.spec_from_file_location("EV", REPO / "_eval_sft250m.py")
EV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EV)           # 复用它的 generate / encode / eos_id_for

EXAM = pathlib.Path("/root/autodl-tmp/_school_exam.jsonl")


def run_stage(name: str, path: str, n: int, device: str) -> dict:
    ck = path if pathlib.Path(path).is_file() else str(REPO / path)
    model, meta = PT.load_ckpt(ck, device)
    bundle = resolve_tokenizer(meta)
    print(f"\n{'='*76}\n[{name}]  {pathlib.Path(ck).name}  "
          f"tok={meta.get('tokenizer_name')}  EOS={EV.eos_id_for(bundle)}\n{'='*76}", flush=True)
    rows = []
    for item in [json.loads(l) for l in EXAM.read_text(encoding="utf-8").splitlines() if l.strip()]:
        prompt = f"问：{item['q']}\n答："
        t0 = time.time()
        text, info = EV.generate(model, bundle, prompt, n=n, no_repeat=3)
        out = (text or "").strip()
        ok = any(m.lower() in out.lower() for m in item["must"])
        rows.append({"g": item["g"], "ctrl": item.get("ctrl", 0), "q": item["q"],
                     "must": item["must"], "out": out, "ok": ok,
                     "sec": round(time.time() - t0, 2)})
        print(f"  {'OK ' if ok else '✗  '} [{item['g']}] {item['q'][:34]:<34} → {out[:52]!r}", flush=True)
    # 汇总
    agg: dict[str, list] = {}
    for r in rows:
        for key in ((r["g"], "留出" if not r["ctrl"] else "对照"), (r["g"], "合计"),
                    ("__all__", "留出" if not r["ctrl"] else "对照"), ("__all__", "合计")):
            agg.setdefault(key, []).append(r["ok"])
    summary = {f"{g}|{k}": {"n": len(v), "ok": sum(v)} for (g, k), v in agg.items()}
    print(f"\n[{name}] ===== 汇总 =====")
    groups = sorted({r["g"] for r in rows})
    print(f"  {'组':<10} {'对照':>10} {'留出':>10} {'合计':>10}")
    for g in groups + ["__all__"]:
        def f(k):
            d = summary.get(f"{g}|{k}", {"n": 0, "ok": 0})
            return f"{d['ok']}/{d['n']}"
        print(f"  {g:<10} {f('对照'):>10} {f('留出'):>10} {f('合计'):>10}")
    return {"stage": name, "ckpt": str(ck), "n_tokens": n,
            "summary": summary, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="append", required=True, help="name=/path/to.pt")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {"stages": {}}
    for spec in a.stage:
        name, _, path = spec.partition("=")
        if not (pathlib.Path(path).is_file() or (REPO / path).is_file()):
            print(f"[{name}] 缺 checkpoint，跳过：{path}", flush=True)
            continue
        res["stages"][name] = run_stage(name, path, a.n, a.device)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
        print(f"\n→ {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
