"""检查 `--scratch`（从零训练）这条路的代码完整性。"""
from __future__ import annotations

import ast
import pathlib
import sys

#: ⚠️ 目标文件原本在 `_dsh_gpu/`，2026-10 精简 `_dsh_gpu`（3550 → 11 个文件）时
#: 已归档到 `D:\_dsh_gpu_archive\_continue_train_ddp.py`，这里要改路径才跑得起来。
P = pathlib.Path(r"D:\my_projects\_dsh_gpu\_continue_train_ddp.py")
src = P.read_text(encoding="utf-8")
try:
    ast.parse(src)
    print("① 语法 OK")
except SyntaxError as e:
    print(f"① ✗ {e}")
    raise SystemExit(2)

checks = {
    "--scratch 参数": 'add_argument("--scratch"' in src,
    "scratch 分支在 build 之前": src.index("if a.scratch:") < src.index("model = model.to(dev)"),
    "硬编码 500M 架构": '"d": 1280' in src and '"layers": 24' in src,
    "scratch 不加载 init": "load_state_dict" in src,
    "scratch 的判据文案": "随机初始化基线" in src,
    "plan.json 记 scratch": '"scratch": a.scratch' in src,
    "no_sync 仍在": "model.no_sync()" in src,
    "有界清理仍在": "清理旧检查点" in src,
    "contextlib 已导入": "import contextlib" in src,
}
ok = True
for k, v in checks.items():
    print(f"② {k}: {'✓' if v else '✗'}")
    ok = ok and v

#: 确认 load_state_dict 只在 else 分支里（scratch 路径绝不能加载旧权重）
i_if = src.index("if a.scratch:")
i_else = src.index("else:", i_if)
i_lsd = src.index("load_state_dict")
print(f"\n③ load_state_dict 位置 {i_lsd} vs else 分支 {i_else}: "
      f"{'✓ 在 else 之后（scratch 不加载）' if i_lsd > i_else else '✗ 危险：scratch 也会加载'}")
if i_lsd < i_else:
    ok = False

#: 参数默认值
print("\n④ 关键默认值：")
for key in ("--lr", "--warmup", "--tokens", "--save-every", "--seq", "--batch"):
    for line in src.splitlines():
        if f'add_argument("{key}"' in line:
            print(f"   {line.strip()}")
            break

print("\n✅ 全部通过" if ok else "\n❌ 有问题")
sys.exit(0 if ok else 3)
