#!/bin/bash
# 提交前凭据扫描：把密码 / 跳板机地址 / paramiko 凭据挡在库外。
#
# 用法：
#   bash ops/tools/_check_secrets.sh            # 扫已跟踪文件
#   bash ops/tools/_check_secrets.sh --all      # 连未跟踪文件一起扫
#
# 退出码：0 干净；1 有命中（**不要提交**）。
set -u
cd "$(dirname "$0")/../.." || exit 2

PAT='seetacloud|connect\.nm[ab][0-9]|connect\.bjb[0-9]|paramiko|passphrase|sshpass'
SELF='ops/tools/_check_secrets.sh'
#: 这两个文件会**提到**关键字（说明用途），不能算命中
SKIP="$SELF ops/diag/README.md docs/运维脚本索引_20261107.md"

if [ "${1:-}" = "--all" ]; then
  LIST=$(find . -type f \( -name '*.py' -o -name '*.sh' -o -name '*.md' -o -name '*.yaml' \
        -o -name '*.json' -o -name '*.txt' \) -not -path './.git/*' -not -path './.venv/*')
else
  LIST=$(git ls-files 2>/dev/null)
fi

[ -z "$LIST" ] && { echo "没有文件可扫"; exit 0; }

HITS=0
for f in $LIST; do
  case " $SKIP " in *" $f "*|*" ${f#./} "*) continue ;; esac
  if grep -qiE "$PAT" "$f" 2>/dev/null; then
    echo "  ⚠️  $f"
    grep -nE "$PAT" "$f" 2>/dev/null | head -3 | sed 's/^/       /'
    HITS=$((HITS + 1))
  fi
done

echo
if [ "$HITS" -gt 0 ]; then
  echo "❌ 有 $HITS 个文件含疑似凭据 —— **不要提交**。"
  echo "   处置：删掉凭据行；若必须保留脚本，改用环境变量（如 \$RSH_HOST / \$RSH_PWD）。"
  exit 1
fi
echo "✅ 未发现凭据。"
exit 0
