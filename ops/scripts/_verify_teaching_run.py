"""验证 teaching/build_corpus.py 现在能直接跑（不需要 -m）。"""
from __future__ import annotations

import subprocess
import sys

ROOT = r"D:\my_projects\Training-a-transformer-from-scratch"


def run(desc: str, args: list[str]) -> None:
    r = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, timeout=180,
                       encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    ok = r.returncode == 0
    print(f"{'✅' if ok else '❌'} {desc}  (rc={r.returncode})")
    if not ok:
        print("   " + out.strip().splitlines()[-1][:200] if out.strip() else "   (无输出)")


def main():
    print("① 直接以脚本路径运行（以前会 import 失败）")
    run("python teaching/build_corpus.py --help",
        [sys.executable, "teaching/build_corpus.py", "--help"])

    print("② 以 -m 方式运行")
    run("python -m teaching.build_corpus --help",
        [sys.executable, "-m", "teaching.build_corpus", "--help"])

    print("③ 主入口 train.py 仍可 import")
    r = subprocess.run([sys.executable, "-c", "import train; print('ok')"],
                       capture_output=True, text=True, cwd=ROOT, timeout=180,
                       encoding="utf-8", errors="replace")
    print(f"{'✅' if r.returncode == 0 else '❌'} import train  (rc={r.returncode})")


if __name__ == "__main__":
    main()
