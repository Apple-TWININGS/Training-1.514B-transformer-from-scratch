# -*- coding: utf-8 -*-
"""外部基座的同款「读文档」探针：用 transformers 加载 HF 模型，跑**同一套题面 + 同一套判据**。

为什么要单独一个脚本：我们自己的臂是自定义 `models/gpt.py` 格式（`_doc_probe.py` 读），
外部模型是 HF 目录（safetensors）。但**题面与判分必须完全一致**，否则"我们做不到 vs 外部能做"
这种对照就等于换了两把尺子。所以这里直接 import `_doc_probe` 里的
`TOOL_DOC / call_of / judge`。

用法：
    python ops/_doc_probe_hf.py --model D:\\my_projects\\_local_models\\Qwen2.5-0.5B-Instruct \\
        --name "Qwen2.5-0.5B-Instruct" --n 80 --out D:\\my_projects\\_dsh_gpu\\doc_probe_qwen05b.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops"))

from ops._doc_probe import TOOL_DOC, call_of, judge  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--bench", default=str(ROOT / "docs" / "bench" / "doc_bench.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=80)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    idx = json.loads((ROOT / "docs" / "doc-index" / "index.json").read_text(encoding="utf-8"))
    lines = json.loads((ROOT / "docs" / "doc-index" / "lines.json").read_text(encoding="utf-8"))
    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))["items"]
    name = a.name or pathlib.Path(a.model).name

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    model.eval()
    print(f"{name} · {len(items)} 题 · CPU 贪心")

    rows, t0 = [], time.time()
    for it in items:
        prompt = TOOL_DOC.replace("{q}", it["q"])
        ids = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=a.n, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        call = call_of(text)
        v = judge(it, text, call, idx, lines)
        rows.append({"id": it["id"], "kind": it["kind"], "q": it["q"], "text": text,
                     "call": call, **v})
        mark = "✓" if v["ok"] else ("·" if v["protocol"] else "✗")
        print(f"  {mark} #{it['id']:>2} [{it['kind']}] 协议 {int(v['protocol'])} 参数 {int(v['arg'])} "
              f"命中 {v['hits']}/{len(v['kws'])} · {(text or '')[:44]!r}")

    n = len(rows)
    for key, label in (("protocol", "① 输出合法 JSON"), ("arg", "② 参数正确"), ("ok", "③ 答对")):
        k = sum(1 for r in rows if r[key])
        print(f"{label}: {k}/{n} = {100*k/n:.1f}%")
    for kind in ("定位", "综合", "拒答"):
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            k = sum(1 for r in sub if r["ok"])
            print(f"  {kind}: {k}/{len(sub)} = {100*k/len(sub):.1f}%")
    print(f"用时 {(time.time()-t0)/60:.1f} 分钟")

    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        print(f"→ {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
