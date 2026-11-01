"""``data.pipeline`` 的 `--local-dir` 路径必须真的能跑。

⚠️ 这条路径**曾经 100% 坏掉**：`_cmd_sample` 调用了 `local_text_files()`，而那个函数
根本不存在（正确的是 `local_documents`）—— NameError。它一直没被发现，是因为没人用
`--local-dir` 建过语料（我们一直走 HF 数据集与 MNBVC）。这是「CLI 里挂着一个从未
被执行的入口」的典型：参数解析、帮助文本、文档全都在，只有那行代码会炸。

所以这里跑**真的 CLI**（不是直接调函数）—— 校验的价值在于走真正会跑的那条路径。
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent

BOOK = "\n\n".join(
    f"第{i}回　宴桃園豪傑三結義\n\n滾滾長江東逝水，浪花淘盡英雄。話說天下大勢，分久必合。\n"
    f"此為第 {i} 段，用來讓留出集有東西可分。"
    for i in range(1, 121)
)


def test_local_dir_builds_a_corpus(tmp_path):
    """`pipeline sample --local-dir` → 产出可用的语料（含 manifest 与分片）。"""
    src = tmp_path / "books"
    src.mkdir()
    (src / "sanguo.txt").write_text(BOOK, encoding="utf-8")
    (src / "xixi.md").write_text(BOOK.replace("三國", "西遊"), encoding="utf-8")
    out = tmp_path / "corpus"

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(PROJECT))
    r = subprocess.run(
        [sys.executable, "-m", "data.pipeline", "sample", "--local-dir", str(src),
         "--target-tokens", "1e5", "--val-frac", "0.05", "--min-chars", "50",
         "--shard-chars", "5000", "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env, timeout=180,
    )
    assert r.returncode == 0, f"CLI 失败：\n{r.stdout[-800:]}\n{r.stderr[-1500:]}"
    assert "local_text_files" not in r.stderr, "又退回了那个不存在的函数"

    mf = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert mf["raw_shards"], "没有产出任何分片"
    assert mf["stats"]["counters"]["docs_kept"] > 0
    # 文档按空行切过：每个文件应当贡献多篇，而不是整本算一篇
    assert mf["stats"]["counters"]["docs_read"] >= 4, mf["stats"]["counters"]
    assert (out / "raw").is_dir()


def test_local_documents_splits_on_blank_lines(tmp_path):
    """`local_documents` 按空行切 —— 整本书算一篇会把 shard_chars 的分片逻辑搞乱。"""
    from data.pipeline import local_documents

    d = tmp_path / "x"
    d.mkdir()
    (d / "a.txt").write_text("甲\n\n乙\n\n丙\n", encoding="utf-8")
    (d / "b.md").write_text("丁\n", encoding="utf-8")
    docs = list(local_documents(d))
    assert docs == ["甲", "乙", "丙", "丁"], docs
