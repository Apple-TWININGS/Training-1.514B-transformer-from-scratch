# -*- coding: utf-8 -*-
"""生成**复现名单**：每个上榜的臂，权重在哪、用哪几份 jsonl 打的、怎么重跑。

为什么要单独一份：排行榜只有分数，没有"凭什么是这个数"。半年后要复现，需要三样东西同时在场：
**权重文件 + 生成出来的逐题记录 + 判据版本**。缺任何一个，那个分数就只能"相信"，不能"验证"。

用法：python ops/recipes/_make_repro_list.py
"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
SD = pathlib.Path(r"D:\my_projects\_sft250m")
MK = pathlib.Path(r"D:\my_projects")

#: 臂 → 本地权重的候选路径（按顺序找第一个存在的）
CKPT = {
    "L1": [SD / "lesson/L1.pt"], "L2": [SD / "lesson/L2.pt"], "L3": [SD / "lesson/L3.pt"],
    "L4": [SD / "lesson/L4.pt"], "L5": [SD / "lesson/L5.pt"], "L6": [SD / "lesson/L6.pt"],
    "L7": [SD / "lesson/L7.pt"], "L8": [SD / "lesson/L8.pt"],
    "N9A": [MK / "_lesson9/N9A.pt"],
    "N9B": [MK / "_lesson9/N9B.pt"],
    "N336S": [MK / "_lesson9/N336S.pt"],
    "sftXL-v4xl": [SD / "sftXL-v4xl.pt"],
    "xlv16": [SD / "sftXL-xlv16.pt"], "xlv17": [SD / "sftXL-xlv17.pt"],
    "xlv11": [SD / "sftXL-xlv11.pt"], "xlv8": [SD / "sftXL-xlv8.pt"],
    "xlclong": [SD / "sftXL-xlclong.pt"], "xlSFv3ctl": [SD / "sftXL-v3ctl.pt"],
    "xlSFv3e60": [SD / "sftXL-v3e60.pt"],
    "r22L": [SD / "sft250m-r22L.pt"],
    "qwen08base": [], "hunyuan-05b": [],
}
#: 远端与 API 的说明（本地没有权重，只能按名字调）
REMOTE = {
    "N9A": "老盒子 `/root/autodl-tmp/_lesson9/N9A.pt`",
    "N9B": "老盒子 `/root/autodl-tmp/_lesson9/N9B.pt`",
    "N336S": "老盒子 `/root/autodl-tmp/_lesson9/N336S.pt`（N336 完工后自动生成）",
    "qwen08base": "外部 API / 本地 `_local_models/`（阿里 Qwen3.5-0.8B 基座）",
    "hunyuan-05b": "外部 API（混元 0.5B 基座）",
}

#: 期中/期末的逐题记录（与 `_board_two_exams.py` 的文件清单一致）
MID_FILES = {
    #: 外部臂没有单臂文件：期中记录在**合并文件**里（一个文件含多条臂），期末才有单臂 jsonl
    "qwen08base": ["_bench200b_v3.jsonl", "_bench200b_v4_new4.jsonl",
                   "_bench200b_v5_safety.jsonl", "_bench200b_v6_agent.jsonl"],
    "hunyuan-05b": ["_bench200b_v3.jsonl", "_bench200b_v4_new4.jsonl",
                    "_bench200b_v5_safety.jsonl", "_bench200b_v6_agent.jsonl"],
    "L6": ["_bench_L6.jsonl"], "L7": ["_bench_L7.jsonl"], "L8": ["_bench_L8.jsonl"],
    "N9A": ["_l9_bench_N9A.jsonl"], "N9B": ["_l9_bench_N9B.jsonl"],
    "N336S": ["_l9_bench_N336S.jsonl"],
}
FIN_FILES = {
    "L6": ["_final_L6.jsonl"], "L7": ["_final_L7.jsonl"], "L8": ["_final_L8.jsonl"],
    "N9A": ["_l9_final_N9A.jsonl"], "N9B": ["_l9_final_N9B.jsonl"],
    "N336S": ["_l9_final_N336S.jsonl"],
}
NAMES = {
    "qwen08base": "qwen08base", "hunyuan-05b": "hunyuan-05b", "xlv16": "xlv16", "xlv17": "xlv17",
    "xlv11": "xlv11", "xlv8": "xlv8", "xlclong": "xlclong", "xlSFv3ctl": "xlSFv3ctl",
    "xlSFv3e60": "xlSFv3e60", "r22L": "r22L", "sftXL-v4xl": "sftXL-v4xl",
}


def has(p: pathlib.Path) -> bool:
    return p.is_file() and p.stat().st_size > 1024


def main() -> int:
    order = ["qwen08base", "hunyuan-05b", "L6", "L7", "L3", "L4", "L2", "L5", "L8",
             "N9B", "N9A", "N336S", "xlv17", "xlclong", "xlv16", "xlv11", "xlv8", "r22L", "sftXL-v4xl"]
    lines = ["# 复现名单：排行榜每个分数对应的权重与记录", "",
             "> 三样必须同时在场才能复现：**权重 + 逐题记录（jsonl）+ 判据版本**。",
             "> 判据版本：**v2 + 代码净化闸**（2026-10-18 起；见 [判据更新-代码净化闸.md](./判据更新-代码净化闸.md)）。", "",
             "| 臂 | 权重 | 期中记录 | 期末记录 | 重跑命令 |", "|---|---|---|---|---|"]
    missing = []
    for arm in order:
        ck = next((p for p in CKPT.get(arm, []) if has(p)), None)
        if ck:
            w = f"`{ck}`"
        else:
            w = REMOTE.get(arm, "（本地无、远端未登记）")
            if not REMOTE.get(arm):
                missing.append(arm)
        mid = MID_FILES.get(arm) or [f"_bench_{arm}.jsonl", f"_bench_local_{arm}.jsonl"]
        fin = FIN_FILES.get(arm) or [f"_final_{arm}.jsonl"]
        m_mid = next((f for f in mid if has(G / f)), None)
        m_fin = next((f for f in fin if has(G / f)), None)
        cmd = ("`python ops/_bench_pt_run.py --ckpt <权重> --bench docs/bench/bench200.json "
               f"--out {m_mid or '…'} --device cuda`")
        lines.append(f"| `{arm}` | {w} | `{m_mid or '缺'}` | `{m_fin or '缺'}` | {cmd} |")
    lines += ["", "## 怎么重跑一张榜", "", "```powershell",
              "python ops/_board_two_exams.py      # 重算两张榜（读上面的 jsonl，不重跑模型）",
              "python ops/_rebase_boards.py        # 换判据后重算基线（比较新臂时必须先跑）",
              "python ops/_report_n336s.py         # N336S 单臂结题表（判据 vs 基线）",
              "```", "",
              "## 复现时的常见坑", "",
              "1. **期中必须剔掉训练过的题号**（`trained_qids()`，当前 81 题）——否则分数会虚高，"
              "这也是 `_report_n336s.py` 第一版犯过的错（用了 300 题而非 219）。",
              "2. **判据一改，全线移动**：净化闸让曲线整体下移 3–8 点，所以`新臂`要和`同一把尺子下重算的基线`比。",
              "3. **`N336` 的 val 不能跨模型比**：它那份子集 manifest 的 `val_tokens=0`，评测抽自训练分片。", ""]
    out = R / "docs" / "bench" / "复现名单.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"→ {out}（{len(order)} 条臂）")
    if missing:
        print("缺权重且未登记远端的臂：", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
