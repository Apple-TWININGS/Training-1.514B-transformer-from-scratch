"""`char` 家族的 fertility **恒等式守卫**：一个字一个 token ⇒ ``chars_per_token == 1.0``。

为什么这条判据值得一个模块，而不是散在脚本里
--------------------------------------------
⚠️ **它是全库唯一一条「不需要参照物就能判对错」的 fertility 断言。** 别的数
（B/token、名次、各粒度的覆盖倍数）都要两份产物互相比才知道谁错；这一条只看一个数。

它确实抓到过一次真错：`research/results/fertility-k12.json` 的 wiki 列给 **1.0325**，
而 `fertility-crossdomain.json` 给 **1.0000**。恒等式直接判定前者错 —— 根因是
`measure_fertility.py` 拿**磁盘字节**当成了文档间的分隔符字符数，而磁盘字节在 Windows 上
被 CRLF 抬高过（wiki-330m 实测 +10,730,158 B），于是 `chars` 被抬高 3.25%。

⚠️ **判据住在仓库外等于没有。** 一条只在人手动跑脚本时才生效的自检，CI 看不见；
而那次错本来就是「人恰好看了一眼」才抓到的。所以判据搬到这里，**外部脚本改为调用它**，
两边只有一份逻辑。

用法::

    from research.fertility_guard import check_char_identity
    violations = check_char_identity(result["tokenizers"])   # 空列表 = 通过

    # 或当 CLI 用（违规时退出码 2，好让调用方拦得住）
    python -m research.fertility_guard research/results/fertility-k12.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402

#: 允许的相对偏差。锚点自检的实测偏差约 6e-9（2/3.3e8），所以 1e-5 留了四个数量级余量，
#: 而真实事故的量级是 3.25e-2 —— 介于两者之间，判得开。
CHAR_IDENTITY_TOL = 1e-5

#: 会被校验的列。`wiki` 走 manifest 账本，`wiki_sample` 走抽样直算，两条路都要钉。
GUARD_COLUMNS = ("wiki", "wiki_sample")


def check_char_identity(tokenizers: dict, *, tol: float = CHAR_IDENTITY_TOL,
                        columns: tuple[str, ...] = GUARD_COLUMNS) -> list[str]:
    """返回违规描述列表，**空列表 = 通过**（不抛异常，方便调用方自己决定怎么处置）。

    判据：`family == "char"` 的分词器，其每一列的 ``chars_per_token`` 必须 = 1.0。
    非 `char` 家族一律跳过 —— 这条恒等式只对「一字符一 token」的词表成立。

    Args:
        tokenizers: ``{名字: 行}``，行里带 ``family`` 与各列的 ``chars_per_token``
        tol: 容差（绝对差）
        columns: 要校验的列名
    """
    out: list[str] = []
    for name, row in sorted(tokenizers.items()):
        if not isinstance(row, dict) or row.get("family") != "char":
            continue
        for col in columns:
            cell = row.get(col)
            if not isinstance(cell, dict):
                continue
            cpt = cell.get("chars_per_token")
            if cpt is None:
                continue
            if abs(cpt - 1.0) > tol:
                out.append(f"{name}/{col}: chars_per_token={cpt:.6f}"
                           f"（偏离 1.0 有 {(cpt - 1) * 100:+.4f}%，容差 {tol:g}）")
    return out


def main() -> int:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="char 恒等式守卫：chars_per_token 必须恰好 1.0")
    ap.add_argument("path", help="measure_fertility 的产物（含 tokenizers 字段）")
    ap.add_argument("--tol", type=float, default=CHAR_IDENTITY_TOL)
    args = ap.parse_args()

    doc = json.loads(pathlib.Path(args.path).read_text(encoding="utf-8"))
    toks = doc.get("tokenizers", doc)
    violations = check_char_identity(toks, tol=args.tol)
    checked = [n for n, r in toks.items() if isinstance(r, dict) and r.get("family") == "char"]
    if violations:
        for v in violations:
            print(f"  ✗ {v}")
        print(f"⚠️ char 恒等式被破坏（校验了 {len(checked)} 个 char 分词器：{checked}）"
              f" ⇒ 该产物的 chars 列不可用")
        return 2
    print(f"  ✓ 通过（{len(checked)} 个 char 分词器：{checked}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
