# 现代架构的 SFT 与评测（N336S 起用）

> 背景：`pretrain500` 这条线用的是 modern 栈（RoPE + Pre-LN + SwiGLU + GQA 4KV + tied），
> 而仓库里原来的 SFT（`research/posttrain.py`）和跑分（`ops/_bench_pt_run.py`）**只认老架构**
> （`models/gpt.py`：MHA + 绝对位置编码）。两条线的 checkpoint 格式也不一样。

## 一、踩到的三个坑（按出现顺序）

| # | 现象 | 根因 | 处理 |
|---|---|---|---|
| 1 | `_n336_after.py` 在 N336 完工后**没跑** | 看护进程 10-19 就死了（pid 43074 不再存在） | 改成 `setsid nohup` 起，并手工跑一次 |
| 2 | `KeyError: 'config'` | `posttrain.load_ckpt`  expects `{config, model, meta}`；`pretrain500` 存的是 `{model, head, step, done}`，**没有 config** | 新写 `research/sft_modern.py`，arch 从同目录 `*.done.json` 读 |
| 3 | `torch.load` 报 `weights_only` 不允许 `torch.torch_version.TorchVersion` | torch≥2.6 默认 `weights_only=True` | 加载器先试安全模式，失败回退 `weights_only=False`（只读自己产的 ckpt） |

## 二、新写的两个东西

### `research/sft_modern.py`
- 用 `GPT500` 建模型（arch 从 `N336.done.json` 读：`d=1024 / 24 层 / 16 头 / 4 KV / hidden 2816 / tied / 65k`）；
- 权重键名与 `pretrain500` 存的完全一致（已核对 `tok_emb/blocks.*/head`），`strict=False` 装进去；
- **只对答案算 loss**（prompt 段 mask），与老 posttrain 的口径一致；
- 存成评测器能读的格式：`{model, head, meta:{arch:"modern", arch_cfg, posttrain:{eos_id}}}`。

### `research/tok65k.py`
- 老 `resolve_tokenizer(meta)` 是按 `tokenizer_name / corpus / corpus_version` 去 `corpus/<名>/tokenized-<版本>/` 找产物；
  modern 线没有这些字段，分词器**只有一份**：`corpus-65k/manifest.json` 的 `tokenizer` 指向的
  `tokenizer.json`（md5 `d35c190f4e43d3ce8c15b1fb470ddb77`）；
- 这个小模块按「hint → 常见路径 → manifest → 报错说清缺什么」找，并提供 `encode/decode/eos_id/vocab_size` 适配层。

### `ops/_bench_pt_run.py` 加了一个分支
- `meta.arch == "modern"` → 用 `GPT500` 装权重；否则走原来的 `models.gpt`。**同一把尺子，两套架构都能跑。**

## 三、N336 的预训练结果（2026-10-20 16:07 完工）

| 项 | 数 |
|---|---:|
| 参数 | **337,694,720**（非 embedding 270,585,856） |
| 步数 / token | 81,380 步 / **6.0B token**（有效 5,999,984,640） |
| 用时 | 162,970.9 s = **45.3 小时** |
| 吞吐 | **36,816 tok/s** |
| 最终 val | **2.2450**（best 2.2450） |
| 混料 | 中文 34.0% / 英文 17.0% / 代码 15.7% / 小说 6.0% / 新闻 3.9% …（每源 0.51 epoch） |

## 四、SFT 复现命令

```bash
# 数据：4750 条（core 1500 + replay 400 + 故事 1425 + 人设 570 + 安全 855）
python -m research.sft_modern \
  --init /root/autodl-tmp/n336/N336.latest.pt \
  --sft  /root/autodl-tmp/_lesson9/lesson9_safe.json \
  --out  /root/autodl-tmp/n336/N336S.pt \
  --steps 3000 --batch 8 --seq 512 --lr 2e-5

# 评测（同一把尺子）
python ops/_bench_pt_run.py --ckpt /root/autodl-tmp/n336/N336S.pt \
  --bench docs/bench/bench_final.json --out /root/autodl-tmp/_lesson9/final_N336S.jsonl --device cuda
python ops/_bench_pt_run.py --ckpt /root/autodl-tmp/n336/N336S.pt \
  --bench docs/bench/bench200.json --out /root/autodl-tmp/_lesson9/bench_N336S.jsonl --device cuda
```
