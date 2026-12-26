set -u
cd ${HOME}/repo || exit 1
# 等 4 个基座的 sanity30 跑完（最多 90 分钟）再跑 top-k 探针
for i in $(seq 1 90); do
  [ -f ${HOME}/_sanity_bases2.done ] && break
  sleep 60
done
PY=${HOME}/miniconda3/bin/python
E=${CKPT_DIR}/eval
{
  echo "[$(date '+%F %T')] sanity 结束状态：$(ls ${HOME}/_sanity_bases2.done 2>/dev/null || echo 超时未完成，仍然开始)"
  echo "== top-k 探针 base80p =="
  $PY -u ops/eval/_topk_probe.py --ckpt ${CKPT_DIR}/ckpt1p5/base80p.pt \
      --out "$E/topk_base80p.json" --k 20
  echo "== top-k 探针 v8.9（SFT 后，做对照）=="
  if [ -f ${CKPT_DIR}/ckpt1p5/sft_v89.pt ]; then
    $PY -u ops/eval/_topk_probe.py --ckpt ${CKPT_DIR}/ckpt1p5/sft_v89.pt \
        --out "$E/topk_v89.json" --k 20
  else
    echo "sft_v89.pt 不存在，跳过对照（先 ls 一下 ckpt1p5 里 v89 的真实文件名）"
    ls -la ${CKPT_DIR}/ckpt1p5/ | tail -8
  fi
  echo "[$(date '+%F %T')] topk 全部完成"
} >> ${HOME}/_topk.log 2>&1
touch ${HOME}/_topk.done
