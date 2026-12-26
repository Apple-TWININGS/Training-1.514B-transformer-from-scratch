# -*- coding: utf-8 -*-
"""给 _train_v2.py 注入可开关的 profiler（2026-12-02）

PROFILE=1 时：训练循环前启动 torch.profiler，跑到第 20 步停，打印 top-15 CUDA kernel
与总耗时，并导出 chrome trace 到 <HOME>/_v2_trace.json。不设 PROFILE 则行为完全不变。
"""
import pathlib
import shutil

P = pathlib.Path("<HOME>/repo/ops/train/_train_v2.py")
BAK = P.with_suffix(".py.bak-prof")
if not BAK.exists():
    shutil.copy2(P, BAK)

t = P.read_text(encoding="utf-8")
if "PROFILE_HELPERS" in t:
    print("已注入过，跳过")
    raise SystemExit(0)

helpers = '''

# ==== PROFILE_HELPERS（临时调试用，PROFILE 未设时不影响） ====
_PROF = {"p": None, "n": 0, "t0": 0.0}


def _prof_start_if_needed() -> None:
    import os as _os
    if _os.environ.get("PROFILE") != "1":
        return
    import time as _t
    import torch as _torch
    _PROF["p"] = _torch.profiler.profile(
        activities=[_torch.profiler.ProfilerActivity.CUDA,
                    _torch.profiler.ProfilerActivity.CPU],
        record_shapes=False, with_stack=False)
    _PROF["p"].__enter__()
    _PROF["t0"] = _t.time()
    _PROF["n"] = 0


def _prof_step_if_needed() -> bool:
    """返回 True 表示已到点、应停止训练。"""
    import os as _os
    if _PROF["p"] is None:
        return False
    _PROF["n"] += 1
    limit = int(_os.environ.get("PROFILE_STEPS", "20"))
    if _PROF["n"] < limit:
        return False
    import time as _t
    p = _PROF["p"]
    p.__exit__(None, None, None)
    dt = _t.time() - _PROF["t0"]
    print(f"[PROFILE] {_PROF['n']} 步 wall {dt:.1f}s · {dt/_PROF['n']:.2f}s/步", flush=True)
    print(p.key_averages().table(sort_by="cuda_time_total", row_limit=15), flush=True)
    try:
        p.export_chrome_trace("<HOME>/_v2_trace.json")
        print("[PROFILE] trace → <HOME>/_v2_trace.json", flush=True)
    except Exception as ex:
        print("[PROFILE] trace 导出失败", ex, flush=True)
    return True
# ==== /PROFILE_HELPERS ====
'''

anchor = "    log_f = log_p.open(\"a\", encoding=\"utf-8\") if rank == 0 else None"
assert anchor in t, "找不到插入锚点"
t = t.replace(anchor, helpers + "\n" + anchor, 1)

t = t.replace("        while schedule.tokens_seen < schedule.total_tokens:",
              "        _prof_start_if_needed()\n        while schedule.tokens_seen < schedule.total_tokens:", 1)

# 在 opt.step() 之后插入检查（训练循环内的那一处）
old = "            opt.step()\n            schedule.advance(step_tokens)"
new = ("            opt.step()\n"
       "            if _prof_step_if_needed():\n"
       "                return\n"
       "            schedule.advance(step_tokens)")
assert old in t, "找不到 opt.step 锚点"
t = t.replace(old, new, 1)

P.write_text(t, encoding="utf-8")
import ast
ast.parse(t)
print("已注入 profiler，语法 OK；备份：", BAK)
