#!/bin/bash
echo "== conda envs =="
ls -d ${HOME}/miniconda3/envs/*/ 2>/dev/null
ls -d /opt/conda/envs/*/ 2>/dev/null
echo "== python bins with tokenizers =="
for p in ${HOME}/miniconda3/envs/*/bin/python /opt/conda/envs/*/bin/python ${HOME}/miniconda3/bin/python /usr/bin/python3 /usr/local/bin/python3; do
  [ -x "$p" ] || continue
  v=$("$p" -c "import tokenizers;print(tokenizers.__version__)" 2>/dev/null | tail -1)
  echo "$p -> ${v:-NO}"
done
echo "== pip index =="
cat /etc/pip.conf 2>/dev/null; cat ~/.pip/pip.conf 2>/dev/null; cat ~/.config/pip/pip.conf 2>/dev/null
echo "== pip3 version =="
pip3 --version 2>&1 | tail -1
echo "== python3 -m pip =="
python3 -m pip --version 2>&1 | tail -1
echo "== recent shell history hints =="
grep -h "python" ${HOME}/.bash_history 2>/dev/null | tail -15
