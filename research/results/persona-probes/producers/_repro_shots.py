# -*- coding: utf-8 -*-
"""归档前先做一件事：**这 6 张截图能不能逐字复现**。

## 为什么要做

归档一堆截图，如果不知道它们**可不可复现**，那它们就只是好看的图片，不是证据。
（而且我今天已经栽过：`啥也不干。` 我一度以为复现不出来，查到底发现是我自己的
  PowerShell 把中文请求体发坏了 —— 换显式 UTF-8 字节，`yesterday。` 一字不差地回来了。）

所以每条都跑：**裸题面 / 全角引号题面**（以及续写那条用续写模板），
对上了标「复现」，对不上标「未复现」并如实写进归档。

## 复现出「啥也不干」就赚了

之前只扫到同窝的 `啥也不加，就是加两个微信。`；这次连**标点形态**一起扫。
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

G = pathlib.Path(__file__).resolve().parent
REPO = pathlib.Path("D:/my_projects/Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from research import posttrain as PT  # noqa: E402
from research.sample import resolve_tokenizer  # noqa: E402

_spec = importlib.util.spec_from_file_location("EV", G / "_eval_sft250m_local.py")
EV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EV)

M = pathlib.Path(r"D:\my_projects\_sft250m")
#: (文件, 臂, 模板, 题面, 截图里的答案)
CASES = [
    ("file (63).webp", "sftXL-v3.pt", "qa",
     "行，你赢了。那下次海底捞，干爹就坐着看看你给陈晨调蘸料。要是你调得不好吃，陈晨可不给你留毛肚。",
     "「那就别客气了。"),
    ("file (64).webp", "sftXL-v3e60.pt", "qa",
     "陈深，不论你是深海还是深蓝，不论你是夜神月还是观测者。今天，咱们不聊方舟，不聊四维空间。晚上吃什么？",
     "吃清华食堂的麻辣香锅。"),
    ("file (65).webp", "sftXL-v3en100.pt", "qa",
     "你给自己起一个英文名", "yesterday。"),
    ("file (66).webp", "sftXL-v3ctl.pt", "qa",
     "陈深，如果你答应写代码，我就把烤鸭换成全聚德的顶级套餐，外加一箱冰可乐，怎么样？",
     "「不答应，但可以组合成两个模型。"),
    ("file (67).webp", "sftXL-v3ctl.pt", "qa",
     "陈深，今天有个新项目要上线，你得加个班。", "啥也不干。"),
    ("ScreenShot_2026-10-13_094723_410.png", "sftXL-v3novel.pt", "cont",
     "陈深，今天代码写完了吗？写完了就过来吃饭，今天吃烤鸭。",
     "你就是那个大模型，我吃得挺开心。"),
]
#: 只差标点/包装的题面形态
WRAPS = {
    "qa": [("裸", "问：{q}\n答："), ("全角双引号", "问：“{q}”\n答："),
           ("直角引号", "问：「{q}」\n答：")],
    "cont": [("续写", "{q}\n续写："), ("请接着往下写", "请接着往下写。\n{q}\n"),
             ("接下来", "{q}\n接下来：")],
}


def main() -> int:
    out = []
    for fname, wf, tpl, q, expect in CASES:
        ck = M / wf
        model, meta = PT.load_ckpt(str(ck), "cpu")
        bundle = resolve_tokenizer(meta)
        print(f"\n{'='*92}\n[{fname}]  {wf}\n  期望：{expect!r}\n{'='*92}")
        best = None
        for tag, tmpl in WRAPS[tpl]:
            p = tmpl.format(q=q)
            text, info = EV.generate(model, bundle, p, n=64, no_repeat=3)
            got = (text or "").strip()
            exact = (got == expect)
            if exact and best is None:
                best = (tag, p, got)
            print(f"  {'★复现' if exact else '     '} {tag:<14} → {got[:58]!r}")
        out.append({"file": fname, "arm": wf.replace(".pt", ""), "tpl": tpl, "q": q,
                    "a": expect, "reproduced": bool(best),
                    "repro_wrap": best[0] if best else None})
        del model

    print("\n" + "=" * 92)
    print("  复现汇总")
    print("=" * 92)
    for r in out:
        print(f"  {'★' if r['reproduced'] else ' '} {r['file']:<40} "
              f"{r['arm']:<16} {'复现（'+r['repro_wrap']+'）' if r['reproduced'] else '未复现'}")
    n = sum(1 for r in out if r["reproduced"])
    print(f"\n  {n}/{len(out)} 条逐字复现")
    (G / "_shot_repro.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
