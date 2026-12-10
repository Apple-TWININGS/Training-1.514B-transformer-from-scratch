# -*- coding: utf-8 -*-
"""判据 v5 —— 610 题尺子的判分器（2026-11-17 快照，可直接拷走用）

用法：
    from judge import judge_item
    v = judge_item(bench_item, model_answer)     # → {"ok": bool, "rate": float, "why": str}
    # bench_item 就是 bench/*.json 里的一条：{dim, q, want, check, max_tok, id}

v5 相对早期版本的四处修正（都由「答案对、却被判错」的真实样本触发）：
  (1) 长度只数正文：剥掉行首序号（1. / 一、/ -）、markdown 装饰和空白；
      题面写「每点/每条…不超过 N 字」时按**最长一行**判，而不是全答案总长
  (2) 短答案宽容：正文 <= 20 字、且缺的不是结论组 → 通过（「线粒体。」算对）
  (3) 排序按实体名：答案里没有 ①②③④ 时，按 want 里实体**首次出现**的顺序比
  (4) 禁用词里的工具名只有真调用才算（`{"tool": "query_db"}` 或 `query_db(...)`）；
      单纯提到不算。另外剔掉 check 里误写成关键词的规格串（len_min:40 之类）
code 维是**执行判据**：抽代码块 → 拼上 bench/code_tests.json 里的 assert 测试 →
跑子进程，通过才算对（只验语法会把 `def rev(s): return s` 判成满分）。

文件：judge.py（入口）· _bench_judge_impl.py（判据主体）· _judge_reasoning_impl.py（推理专用）
"""
from __future__ import annotations

from _bench_judge_impl import judge_code, judge_item  # noqa: F401
from _judge_reasoning_impl import judge_reasoning  # noqa: F401

__all__ = ["judge_item", "judge_code", "judge_reasoning"]
