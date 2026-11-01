"""pytest 根配置。

作用：把仓库根目录放进 ``sys.path``，使 ``models`` / ``data`` / ``metrics`` /
``research`` 在任何工作目录下都能被导入，而不依赖调用时的 cwd。

没有它时，``tests/`` 里带 ``__init__.py`` 会让 pytest 把 *包父目录* 插入 sys.path，
行为随 pytest 版本与 rootdir 推断变化；显式声明更稳。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
