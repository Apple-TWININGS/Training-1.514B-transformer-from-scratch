#!/bin/bash
# 停机 → 替换 qa_v2 → 复检（**不启动训练**，由人工确认后再单独启动）
set -u
PY=${HOME}/miniconda3/bin/python
CK=${CKPT_DIR}/ckpt_31b_v2
V21=${CKPT_DIR}/corpus-v21
SRC=$V21/qa_v2
CLEAN=${CKPT_DIR}/new4/qa_v2_clean
BAK=$V21/qa_v2.raw
LOG=${HOME}/_swap.log

exec > >(tee -a "$LOG") 2>&1
echo "########## 替换 qa_v2  $(date '+%F %T') ##########"

echo
echo "=== 1. 记录旧数据软链目标（回滚用） ==="
find "$SRC" -maxdepth 1 -name '*.bin' -type l -printf '%f -> %l\n' > ${HOME}/_qa_v2_old_links.txt
echo "  已写 ${HOME}/_qa_v2_old_links.txt（$(wc -l < ${HOME}/_qa_v2_old_links.txt) 行）"
head -2 ${HOME}/_qa_v2_old_links.txt | sed 's/^/    /'

echo
echo "=== 2. 停训练 ==="
PID=$(ps aux | grep -m1 'python.*_train_1b_v2' | awk '{print $2}')
if [ -z "${PID:-}" ]; then echo "  没找到训练进程，可能已停"; else
  echo "  PID=$PID（先 SIGTERM）"
  kill -TERM "$PID" 2>/dev/null
  for i in $(seq 1 20); do sleep 2; ps -p "$PID" >/dev/null 2>&1 || { echo "  已退出（${i}0s）"; break; }; done
fi
pkill -f 'ops/train/_train_1b_v2.py' 2>/dev/null
sleep 6
LEFT=$(pgrep -fc '_train_1b_v2.py' || true)
echo "  剩余训练进程 = ${LEFT:-0}"
tail -1 "$CK/log.jsonl" | sed 's/^/  停机前末条日志：/'

echo
echo "=== 3. 等显存释放 ==="
for i in $(seq 1 40); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | tr '\n' ' ' | sed 's/ *$//')
  if [ "$USED" = "0 0" ]; then echo "  ✅ 两张卡都为 0 MiB（第 ${i} 次）"; break; fi
  sleep 3
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/    /'

echo
echo "=== 4. 替换目录 ==="
if [ -d "$BAK" ]; then echo "  ❌ $BAK 已存在，为防覆盖而中止"; exit 11; fi
mv "$SRC" "$BAK"      || { echo "  ❌ 旧目录改名失败"; exit 12; }
mv "$CLEAN" "$SRC"    || { echo "  ❌ 新目录移入失败，正在回滚"; mv "$BAK" "$SRC"; exit 13; }
echo "  $SRC ← 新数据"
echo "  $BAK ← 旧数据（软链）"
echo "  分片数 = $(ls "$SRC"/*.bin 2>/dev/null | wc -l) · 软链数 = $(find "$SRC" -maxdepth 1 -name '*.bin' -type l | wc -l)"
du -sh "$SRC" | sed 's/^/    /'

echo
echo "=== 5. 复检（--after-stop） ==="
cd ${HOME}/repo || exit 14
"$PY" ${HOME}/_preflight_gate.py --after-stop > ${HOME}/_gate_after.txt 2>&1
GRC=$?
echo "  闸门退出码 = $GRC（0=全绿 · 2=仅WARN · 1=有FAIL）"
tail -n 30 ${HOME}/_gate_after.txt

echo
if [ "$GRC" -eq 1 ]; then
  echo "########## ❌ 复检有 FAIL —— **不启动**。回滚命令： ##########"
  echo "  mv $SRC $CLEAN && mv $BAK $SRC"
  exit 20
fi
echo "########## ✅ 复检通过（无 FAIL）。可以启动；启动脚本 ${HOME}/_relaunch.sh ##########"
