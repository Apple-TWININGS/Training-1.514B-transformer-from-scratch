"""把训练机上 ``*.report.json`` 收进 ``research/results/``，并**生成**来源清单。

为什么要生成清单而不是手写
--------------------------
这份清单是这些产物的**唯一出处**：远程路径、md5/sha256、字节数、机器。
手写的话它会在第一次改名/重传时就失效，而且失效得看不出来 —— 那正是本仓库
「文档里的数字与真实值不一致」的老毛病。清单在这里由字节算出，
``tests/test_posttrain_reports.py`` 再拿它对账，任何一次改动都跑不掉。

用法（两步都在**仓库外**的下载目录上做，脚本本身不联网）
------------------------------------------------------
1. 打包下载（``_dsh_gpu/ssh_run.py``，只读）::

       python ssh_run.py --env gpu.env.<TRAIN_HOST>.bak get /tmp/cs-reports.tgz ./cs-reports.tgz
       tar -xzf cs-reports.tgz -C <SRC>

2. 归位 + 生成清单::

       python -m research.assemble_posttrain_reports --src <SRC>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys

PROJECT = pathlib.Path(__file__).resolve().parents[1]
OUT = PROJECT / "research" / "results"
MANIFEST = OUT / "posttrain-reports-manifest.json"

#: 远程目录 → 本仓库文件名。左边是 ``<CKPT_DIR>/`` 下的相对路径，
#: 右边是入库名：**保留远程的序号前缀**（``0-`` ``1-`` ``2-`` ``3-``），
#: 因为那正是「谁是基座、谁是 CPT」的信息，改名会把它抹掉。
MAPPING: list[tuple[str, str]] = [
    ("posttrain/0-base.report.json", "posttrain-report-0-base.json"),
    ("posttrain/1-cpt.report.json", "posttrain-report-1-cpt-mdmix.json"),
    ("posttrain/2-sft.report.json", "posttrain-report-2-sft.json"),
    ("posttrain/3-dpo.report.json", "posttrain-report-3-dpo.json"),
    ("posttrain/SUMMARY.md", "posttrain-report-0-SUMMARY.md"),
    ("posttrain-classics/1-cpt.report.json", "posttrain-report-cpt-classics-mix.json"),
    ("posttrain-classics2/1-cpt.report.json", "posttrain-report-cpt-classics-mix2.json"),
    ("posttrain-sft-notes/0-base.report.json", "sft-notes-report-0-base.json"),
    ("posttrain-sft-notes/2-sft-a.report.json", "sft-notes-report-2-sft-a.json"),
    ("posttrain-sft-notes/2-sft-b.report.json", "sft-notes-report-2-sft-b.json"),
    ("posttrain-sft-notes/2-sft-c.report.json", "sft-notes-report-2-sft-c.json"),
    ("posttrain-sft-notes/2-sft-wiki.report.json", "sft-notes-report-2-sft-wiki.json"),
]

MACHINE = ("NVIDIA A800 80GB PCIe (AutoDL <TRAIN_HOST>); torch 2.11.0+cu128; "
           "cuda 12.8; device cuda:0")
PRODUCER = "research/posttrain.py（--report 参数写出；每个阶段一份）"
FETCH = ("python ssh_run.py --env gpu.env.<TRAIN_HOST>.bak get /tmp/cs-reports.tgz ./cs-reports.tgz "
         "&& tar -xzf cs-reports.tgz -C <SRC> && python -m research.assemble_posttrain_reports --src <SRC>")
REMOTE_ROOT = "<CKPT_DIR>"


def _digests(path: pathlib.Path) -> tuple[str, str, int]:
    raw = path.read_bytes()
    return hashlib.md5(raw).hexdigest(), hashlib.sha256(raw).hexdigest(), len(raw)


def main() -> int:
    from console_utf8 import enable_utf8_output      # 本模块不往 sys.path 里塞仓库根

    enable_utf8_output()                             # ⚠️ 下面要打印 ⚠️/中文
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="下载并解包后的目录（含 posttrain*/ 子树）")
    args = ap.parse_args()
    src = pathlib.Path(args.src)

    entries, missing = [], []
    for rel_remote, name in MAPPING:
        s = src / rel_remote
        if not s.is_file():
            missing.append(rel_remote)
            continue
        dst = OUT / name
        shutil.copyfile(s, dst)                 # 二进制复制，不做行尾转换
        md5, sha256, size = _digests(dst)
        entries.append({"file": name, "remote": f"{REMOTE_ROOT}/{rel_remote}",
                        "md5": md5, "sha256": sha256, "bytes": size})
    if missing:
        print("⚠️ 缺这些文件，清单会不完整：", missing, file=sys.stderr)

    MANIFEST.write_text(json.dumps(
        {"machine": MACHINE, "producer": PRODUCER, "fetch": FETCH,
         "note": "md5/sha256 由字节算出；tests/test_posttrain_reports.py 逐个对账",
         "n_files": len(entries), "files": entries},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
        newline="\n")   # 仓库 .gitattributes 是 text=auto eol=lf ⇒ 别在 Windows 上写 CRLF
    print(f"已归位 {len(entries)} 份产物，清单 → {MANIFEST.relative_to(PROJECT)}")
    for e in entries:
        print(f"  {e['md5']}  {e['bytes']:>5} B  {e['file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
