#!/bin/bash
#: 用 ast.parse 的 feature_version 卡 3.11 语法（PEP 701 的嵌套引号 f-string 会被揪出来）
for f in ${HOME}/_chk_train.py ${HOME}/_chk_weight.py; do
  echo "== $f =="
  ${HOME}/miniconda3/bin/python - "$f" <<'PY'
import ast, sys
p = sys.argv[1]
src = open(p, encoding="utf-8").read()
try:
    ast.parse(src, feature_version=(3, 11))
    print("  3.11 语法 OK")
except SyntaxError as e:
    print(f"  ❌ 3.11 不兼容：{e.msg} (line {e.lineno})")
    print("     " + (e.text or "").strip()[:120])
PY
done
echo "== 训练器导入检查（不启动分布式）=="
cd ${CKPT_DIR}/evrepo 2>/dev/null || cd ${HOME}
${HOME}/miniconda3/bin/python - <<'PY'
import ast
src = open("${HOME}/_chk_train.py", encoding="utf-8").read()
tree = ast.parse(src)
names = [n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)]
froms = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
print("  导入：", sorted(set(names))[:8], "| from:", sorted(set(froms))[:8])
PY
