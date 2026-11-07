# -*- coding: utf-8 -*-
"""把过滤后的 megamath 换进去，并更新 profiles_v3 的实测可用量。

只做三件事，每件都可回滚：
  1) 统计 megamath_f 的真实 token 数
  2) 备份并更新 v21_profiles_v3.json 里 megamath 的 masked_tokens
  3) 目录切换：megamath -> megamath_orig_links，megamath_f -> megamath

用法：
  python _swap_megamath.py            # 只报告，不动
  python _swap_megamath.py --apply    # 执行
"""
import json
import pathlib
import shutil
import sys

CORP = pathlib.Path("/root/autodl-tmp/corpus-v21")
SRC = CORP / "megamath"
NEW = CORP / "megamath_f"
OLD = CORP / "megamath_orig_links"
PROF = pathlib.Path("/root/v21/v21_profiles_v3.json")
APPLY = "--apply" in sys.argv


def tok(p: pathlib.Path) -> int:
    return sum(b.stat().st_size for b in p.glob("*.bin")) // 2


n_new = tok(NEW)
n_old = tok(SRC)
print("源（符号链接指向实体）token = %.1fM" % (n_old / 1e6))
print("过滤后 token             = %.1fM（保留 %.2f%%）"
      % (n_new / 1e6, 100 * n_new / max(1, n_old)))

q = json.loads(pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
               .read_text(encoding="utf-8"))["by_bucket"]
tab = json.loads(PROF.read_text(encoding="utf-8"))
old_v = float(tab.get("megamath", {}).get("masked_tokens") or 0)
print("\nprofiles_v3 里 megamath.masked_tokens = %.1fM -> %.1fM"
      % (old_v / 1e6, n_new / 1e6))
mathq = q.get("math", 0)
print("math 桶配额 %.0fM ⇒ 轮数 %.2f -> %.2f"
      % (mathq / 1e6, mathq / max(old_v, 1), mathq / max(n_new, 1)))

if not APPLY:
    print("\n（只报告模式；加 --apply 执行）")
    raise SystemExit(0)

#: 1) 备份 profiles_v3
bak = PROF.with_suffix(".json.bak_premm")
if not bak.is_file():
    shutil.copy2(PROF, bak)
    print("已备份 %s" % bak)
tab["megamath"]["masked_tokens"] = n_new
PROF.write_text(json.dumps(tab, ensure_ascii=False, indent=1), encoding="utf-8")
print("已更新 profiles_v3")

#: 2) 目录切换
if OLD.exists():
    raise SystemExit("❌ %s 已存在，先人工确认" % OLD)
SRC.rename(OLD)
NEW.rename(SRC)
print("目录已切换：%s -> %s；%s -> %s" % (OLD, SRC, NEW, SRC))
print("现在 corpus-v21/megamath 下有 %d 个真实分片（非链接）"
      % len(list(SRC.glob("*.bin"))))
