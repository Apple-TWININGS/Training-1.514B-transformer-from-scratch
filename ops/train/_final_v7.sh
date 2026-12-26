#!/bin/bash
# 去掉 go_plus_dd（49.7% 内部重复，24.7M token 的生成代码样板），建 corpus-v7
set -u
T=${CKPT_DIR}
PY=${HOME}/miniconda3/bin/python
Q=$T/corpus-clean/_quarantine

echo "════ ① 隔离 go_plus_dd ════"
#: 理由：闸实测 49.7% 内部重复（SELF_MIN=0.85 不允许）。
#: 它是 google-api-go-client 之类的**生成代码样板**（单块重复 629 次），
#: 只有 0.0247B（全语料 0.28%），内容上不承载真实 Go 语言分布。
#: 为了不破闸的规矩（一个 profile 内部重复不能超过 15%），整份丢掉。
if [ -f $T/corpus-clean/go_plus_dd.bin ]; then
  sz=$(( $(stat -c %s $T/corpus-clean/go_plus_dd.bin) / 2000000 ))
  mv -f $T/corpus-clean/go_plus_dd.bin $Q/
  echo "  → 隔离 go_plus_dd（${sz}M token）"
fi
#: 顺便看还有没有别的 *_dd 卡在闸上
echo "  剩余 _dd 文件："
ls -1 $T/corpus-clean/*_dd.bin 2>/dev/null | sed 's|.*/|    |'

echo
echo "════ ② 建 corpus-v7 ════"
cd $T
rm -rf $T/corpus-v7
setsid nohup $PY -u _gate_corpus_v4.py --out $T/corpus-v7 \
  > ${HOME}/_v7c.log 2>&1 < /dev/null &
sleep 640
tail -22 ${HOME}/_v7c.log
