#!/bin/bash
echo "== backup021 子目录 =="; du -sh /root/autodl-tmp/backup021/* 2>/dev/null | sort -h
echo "== from021 子目录 =="; du -sh /root/autodl-tmp/from021/* 2>/dev/null | sort -h
echo "== ours =="; ls -lh /root/autodl-tmp/ours/ 2>/dev/null
echo "== base_probe =="; ls -lh /root/autodl-tmp/base_probe/ 2>/dev/null
echo "== offload021 =="; ls -lh /root/autodl-tmp/offload021/ 2>/dev/null
echo "== python =="; /root/miniconda3-py311/bin/python -c "import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())" 2>&1 | tail -1
echo "== backup002 =="; du -sh /root/autodl-tmp/backup002/* 2>/dev/null | sort -h | tail -8
