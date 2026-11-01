#!/bin/bash
set -u
T=/root/autodl-tmp
echo "===== ab336 里那两个 .pt 是已取消那条实验的半成品（bpe-32000 另一套分词，主线上用不到）====="
ls -la $T/ab336/*.pt 2>/dev/null | awk '{printf "  %-46s %s\n", $9, $5}'
rm -f $T/ab336/*.pt
echo "  ✓ 已删（日志 .log/.jsonl 保留作证据）"
echo
echo "===== 最终状态 ====="
df -h $T | tail -1 | sed 's/^/  盘：/'
echo "  M500: step $(tail -1 $T/pretrain500/M500.jsonl | grep -o '"step": [0-9]*') · $(tail -1 $T/pretrain500/M500.jsonl | grep -o '"tok_per_s": [0-9]*') · $(tail -1 $T/pretrain500/M500.jsonl | grep -o '"eta_h": [0-9.]*')"
echo "  wave: $(pgrep -fc '^bash /root/autodl-tmp/_supplement_wave\.sh' 2>/dev/null || echo 0) · chain: $(pgrep -fc '^bash _chain_restart_m500' 2>/dev/null || echo 0)"
echo "  语料：$(/root/miniconda3-py311/bin/python -c "import json,pathlib;m=json.loads(pathlib.Path('$T/corpus-65k/manifest.json').read_text());print(f\"{len(m['profiles'])} 路 / {sum(v['train_tokens'] for v in m['profiles'].values())/1e9:.3f}B\")")"
tail -2 $T/_supplement5.log | sed 's/^/    /'