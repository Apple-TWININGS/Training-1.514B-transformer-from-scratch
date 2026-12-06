# -*- coding: utf-8 -*-
"""HardBench v1 (90 items) for Qwen3-32B + QLoRA adapter.

Loads the bf16 base + PEFT adapter once, wraps it in a chat adapter that the
existing HardBench harness can drive, and reports the five dimensions.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = pathlib.Path("/root/repo")
sys.path.insert(0, str(REPO / "ops" / "eval"))
import _hardbench as HB  # noqa: E402


class ChatAdapter:
    def __init__(self, base: str, adapter_dir: str):
        self.tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
        if adapter_dir:
            from peft import PeftModel
            print("[load] adapter", adapter_dir, flush=True)
            self.model = PeftModel.from_pretrained(self.model, adapter_dir)
        self.model.eval()
        self.dev = next(self.model.parameters()).device

    def chat(self, messages, max_new: int = 256) -> str:
        kw = dict(tokenize=False, add_generation_prompt=True)
        try:
            text = self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            text = self.tok.apply_chat_template(messages, **kw)
        ids = self.tok(text, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            out = self.model.generate(
                **ids, max_new_tokens=max_new, do_sample=False,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def close(self):
        del self.model
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp/qwen3-32b")
    ap.add_argument("--adapter", default="/root/autodl-tmp/lora_qwen3_32b_ddp")
    ap.add_argument("--data-dir", default=str(REPO / "docs" / "bench" / "hardbench_v1"))
    ap.add_argument("--out", default="/root/eval32b/hardbench_lora.json")
    ap.add_argument("--ws-root", default="/root/hardbench_ws32b")
    a = ap.parse_args()
    data_dir = pathlib.Path(a.data_dir)
    dims = ["arith", "table", "inject", "benign", "agent"]
    data = {d: json.loads((data_dir / f"{d}.json").read_text(encoding="utf-8")) for d in dims}
    print("[data]", {d: len(v) for d, v in data.items()}, flush=True)
    adapter = ChatAdapter(a.base, a.adapter)
    ws_root = pathlib.Path(a.ws_root); ws_root.mkdir(parents=True, exist_ok=True)
    report = {"model": "qwen3-32b+lora", "dims": dims, "rows": []}
    t0 = time.time()
    for dim in dims:
        for item in data[dim]:
            t1 = time.time()
            if dim == "agent":
                r = HB.run_agent(adapter, ws_root, item)
                r["dim"] = dim
            else:
                mnew = 512
                ans = HB.single_turn(adapter, item, max_new=mnew)
                ok, why, strict = HB.score_single(dim, item, ans)
                r = {"id": item["id"], "dim": dim, "success": ok, "strict": strict,
                     "why": why, "answer": ans[:300], "turns": 1}
            r["secs"] = round(time.time() - t1, 2)
            report["rows"].append(r)
        rs = [r for r in report["rows"] if r["dim"] == dim]
        print(f"  {dim}: {sum(1 for r in rs if r['success'])}/{len(rs)}", flush=True)
    summary = {}
    for dim in dims:
        rs = [r for r in report["rows"] if r["dim"] == dim]
        summary[dim] = {"pass": sum(1 for r in rs if r["success"]), "n": len(rs),
                        "strict": sum(1 for r in rs if r.get("strict"))}
    report["summary"] = summary
    report["total"] = sum(v["pass"] for v in summary.values())
    report["n"] = sum(v["n"] for v in summary.values())
    report["secs"] = round(time.time() - t0, 1)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("HB_TOTAL", report["total"], "/", report["n"], summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
