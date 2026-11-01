"""把本机所有分词器产物（带 meta.json 的 tokenizer 目录）镜像到 worker。

为什么需要
----------
页面给「老栈」的臂（250M/336M 那批，char/BPE 分词器）找分词器时走
`research/sample.py: resolve_tokenizer`，规则是：

    <repo>/corpus/<语料名>/tokenized-<版本>/<分词器名>-pad<pad>/tokenizer/meta.json

worker 上没有 `corpus/` 这棵树，所以报「找不到 chat-pad32000 分词产物」。
这些目录很小（28 个 / 24 MB），直接原样镜像过去即可。

另外 65k 的「新栈」臂要 `<repo>/docs/doc-index/_tok65k.json`，这里一并传。
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
SSH = [sys.executable, r"D:\my_projects\_dsh_gpu\ssh_run.py", "--env", r"D:\my_projects\_dsh_gpu\gpu.env.worker"]
SSH_CWD = r"D:\my_projects\_dsh_gpu"

dirs = [d for d in REPO.glob("corpus/*/tokenized-*/*/tokenizer") if (d / "meta.json").is_file()]
print(f"找到 {len(dirs)} 个分词器目录")

ok = fail = 0
for d in dirs:
    rel = d.relative_to(REPO).as_posix()          # corpus/k12-mix/tokenized-.../xxx/tokenizer
    remote_dir = f"D:/from-laptop/repo/{rel}/"
    #: 目标目录先建
    r = subprocess.run(SSH + [f"New-Item -ItemType Directory -Force -Path '{remote_dir}' | Out-Null; 'ok'"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=SSH_CWD)
    for f in sorted(d.iterdir()):
        if not f.is_file():
            continue
        r = subprocess.run(SSH + ["put", str(f), remote_dir + f.name],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=SSH_CWD)
        if r.returncode == 0:
            ok += 1
        else:
            fail += 1
            print(f"  ❌ {rel}/{f.name}: {(r.stderr or '')[:80]}")

print(f"上传完成：成功 {ok} 个文件 · 失败 {fail}")

#: 65k 的「新栈」入口
tok65 = REPO / "docs" / "doc-index" / "_tok65k.json"
if tok65.is_file():
    r = subprocess.run(SSH + ["put", str(tok65), "D:/from-laptop/repo/docs/doc-index/_tok65k.json"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=SSH_CWD)
    print(f"65k 分词器：{'✅ 已传' if r.returncode == 0 else '❌ ' + (r.stderr or '')[:100]}"
          f"（{tok65.stat().st_size/1e6:.1f} MB）")
else:
    print(f"⚠️ 本机没有 {tok65}")
