"""build_corpus.py — 转发入口。

语料构建已迁移到 `data/build_corpus.py`。本文件保留以兼容旧调用，内部直接调用新模块。

两种跑法都支持：
    python teaching/build_corpus.py ...      （脚本路径）
    python -m teaching.build_corpus ...      （模块方式）
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

#: ⚠️ 直接 `python teaching/build_corpus.py` 时 sys.path[0] 是 teaching/，
#: `from data.build_corpus import main` 会 ModuleNotFoundError。
#: 把仓库根插到最前面即可；必须放在 docstring 之后、正式 import 之前。
_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.build_corpus import main  # noqa: E402

if __name__ == "__main__":
    main()
