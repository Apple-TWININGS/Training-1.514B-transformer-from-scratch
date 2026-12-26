#!/bin/bash
set -u
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> "$@"; }
echo '=== 051 ${HOME}/sa_hgnn ==='
du -sh ${HOME}/sa_hgnn; find ${HOME}/sa_hgnn -type f | wc -l
echo '=== 010 ${HOME}/sa_hgnn ==='
R 'du -sh ${HOME}/sa_hgnn; find ${HOME}/sa_hgnn -type f | wc -l'
echo '=== 文件清单差异（相对路径）==='
A=$(cd ${HOME}/sa_hgnn && find . -type f | sort)
B=$(R "cd ${HOME}/sa_hgnn && find . -type f | sort")
echo "051 独有 $(comm -23 <(echo "$A") <(echo "$B") | grep -c .) 个"
comm -23 <(echo "$A") <(echo "$B") | head -10
echo "010 独有 $(comm -13 <(echo "$A") <(echo "$B") | grep -c .) 个"
comm -13 <(echo "$A") <(echo "$B") | head -10
echo '=== 关键文件在两个机器上的大小 ==='
for f in README.md PSEUDOCODE.md runs_dblp.log; do
  a=$(stat -c %s ${HOME}/sa_hgnn/$f 2>/dev/null || echo -)
  b=$(R "stat -c %s ${HOME}/sa_hgnn/$f 2>/dev/null || echo -" | tr -d '\r')
  echo "  $f  051=$a  010=$b"
done
