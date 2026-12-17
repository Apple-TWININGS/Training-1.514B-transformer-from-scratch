"""``research/k12_mixed_domain.py`` 与它的两张表的守卫。

为什么需要它：Table 20/21 的数字全部来自两个 JSON 产物，而**产物的口径是最容易出错
的地方** —— 具体到本模块，有两处只要写错就会安静地给出错结论：

1. **旧版 `normalize()` 是手抄还是取自 git。** 手抄一份会随架构改动漂移，而漂移的
   后果是「版本差」这个限定值本身错了。所以这里断言：取到的那一版**确实**会压掉
   行首缩进，而当前的 `normalize()` **不会** —— 两个方向都要钉，否则「取到了但其实是
   同一版」会全绿。
2. **表里的 B/token 必须逐位等于产物。** 表是给人读的，抄错一位没人会发现。
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.pipeline import normalize  # noqa: E402
from research import summary_tables as ST  # noqa: E402
from research.k12_mixed_domain import load_pre_fix_normalize  # noqa: E402

RESULTS = PROJECT / "research" / "results"
PROBE = "def f():\n    return 1\n\n\n\n\nx\n"


@pytest.mark.skipif(not (RESULTS / ST.K12_MIXED_JSON).is_file(),
                    reason=f"{ST.K12_MIXED_JSON} 不在（跑 python -m research.k12_mixed_domain）")
def test_pre_fix_normalize_is_taken_from_git_not_restated():
    """旧版 normalize 必须取自 git，且它**确实**压掉行首缩进；现版不会。"""
    pre_fix, meta = load_pre_fix_normalize()
    if not meta["available"]:
        pytest.skip(f"git 历史不可用（浅克隆/历史被重写）：{meta.get('error')}")
    assert re.search(r"\b[0-9a-f]{7,40}\b", meta["rev"]), meta["rev"]
    assert pre_fix(PROBE) == "def f():\n return 1\n\nx", repr(pre_fix(PROBE))
    assert normalize(PROBE) == "def f():\n    return 1\n\nx", repr(normalize(PROBE))


@pytest.mark.skipif(not (RESULTS / ST.FERTILITY_K12_JSON).is_file(),
                    reason=f"{ST.FERTILITY_K12_JSON} 不在（跑 measure_fertility.py）")
def test_k12_fertility_table_matches_the_artifact():
    """Table 20 的每一格必须逐位等于产物里的 B/token，且不许出现裸破折号。"""
    d = json.loads((RESULTS / ST.FERTILITY_K12_JSON).read_text(encoding="utf-8"))
    text = ST.table_k12_fertility()
    assert "✗" in text, "subchar 在三列里有两列失败，表里必须看得见"
    for name, row in d["tokenizers"].items():
        cell = row.get("k12", {}).get("bytes_per_token")
        if cell is None:
            continue
        assert f"{cell:.4f}" in text, f"{name} 的 k12 B/token {cell:.4f} 不在表里"
    for line in text.splitlines():
        if line.startswith("|") and set(line) > set("|-: "):
            assert not any(c.strip() == "—" for c in line.strip("|").split("|")), line


@pytest.mark.skipif(not (RESULTS / ST.K12_MIXED_JSON).is_file(),
                    reason=f"{ST.K12_MIXED_JSON} 不在（跑 python -m research.k12_mixed_domain）")
def test_math_symbol_table_pins_single_token_ownership():
    """Table 21 里「单字符 = 1 token」必须与产物的逐符号实测一致。

    实测锚点：`char` 在 108 个探针字符上**全部**是 1 个 token，`byte` 只有 42 个
    （汉字在字节级是 3 个 token）。两个方向都钉，避免表与产物各说各话。
    """
    d = json.loads((RESULTS / ST.K12_MIXED_JSON).read_text(encoding="utf-8"))
    own = d["math_symbols"]["n_single_token_by_tokenizer"]
    assert own["char-pad32000"] == d["math_symbols"]["n_chars"], own
    assert own["byte-pad32000"] < own["char-pad32000"] / 2, own
    text = ST.table_k12_math_symbols()
    assert f"| `char` | {own['char-pad32000']} |" in text
    assert f"| `byte` | {own['byte-pad32000']} |" in text
