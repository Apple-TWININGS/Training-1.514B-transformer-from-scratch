# -*- coding: utf-8 -*-
"""核对拉回来的补课权重：大小、zip 完整性、能不能真的生成一句话。

为什么三步都要：`.pt` 是 zip 容器 ⇒ 大小对不代表能读（半截文件大小也可能凑巧接近），
`is_zipfile` 只读文件尾的中央目录（毫秒级）就能把「半截/损坏」和「完好」分开；
最后真跑一次 `generate`，才算「页面点得动」。

用法：python ops/_verify_lesson_weights.py --dir "D:\\my_projects\\_sft250m\\lesson"
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import zipfile

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gen", default="L6", help="跑一条真的生成来验收（默认 L6）")
    a = ap.parse_args()

    d = pathlib.Path(a.dir)
    bad = 0
    files = sorted(d.glob("L?.pt"))
    if not files:
        print(f"{d} 里没有 L?.pt")
        return 1
    for p in files:
        size = p.stat().st_size
        ok_zip = False
        try:
            ok_zip = zipfile.is_zipfile(p)
        except OSError:
            ok_zip = False
        print(f"  {p.name:8s} {size / 1048576:7.0f} MB · zip {'✓' if ok_zip else '✗'}")
        if not ok_zip:
            bad += 1
    print(f"{len(files)} 个文件 · 坏 {bad} 个")

    #: 真跑一次：能加载 + 能出字，才算「页面点得动」
    target = d / f"{a.gen}.pt"
    if target.is_file():
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from _greet_probe import gen, load_ckpt                 # noqa: PLC0415
        model, bundle, eos = load_ckpt(str(target))
        r = gen(model, bundle, eos, "问：你好\n答：", 32)
        print(f"  生成验收（{a.gen}）：{r['text'].strip()[:60]!r} · {r['n_tokens']} token · 停因 {r['stop_why']}")
    else:
        print(f"  跳过生成验收：{target} 不在")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
