#!/bin/bash
echo "== backup021 子目录 =="; du -sh ${CKPT_DIR}/backup021/* 2>/dev/null | sort -h
echo "== from021 子目录 =="; du -sh ${CKPT_DIR}/from021/* 2>/dev/null | sort -h
echo "== ours =="; ls -lh ${CKPT_DIR}/ours/ 2>/dev/null
echo "== base_probe =="; ls -lh ${CKPT_DIR}/base_probe/ 2>/dev/null
echo "== offload021 =="; ls -lh ${CKPT_DIR}/offload021/ 2>/dev/null
echo "== python =="; ${HOME}/miniconda3-py311/bin/python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())" 2>&1 | tail -1
echo "== backup002 =="; du -sh ${CKPT_DIR}/backup002/* 2>/dev/null | sort -h | tail -8
