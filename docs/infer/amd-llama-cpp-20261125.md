# 在 AMD 显卡上跑 llama.cpp：1.5B SFT 臂 → GGUF（2026-11-25）

> 机器：**MacBookPro16,1 / Boot Camp Windows** · i9-9880H · 16 GB RAM · **AMD Radeon Pro 5500M 4 GB**
> 驱动：26.20.13003.5002（Boot Camp 自带） · llama.cpp **b12716**

## 1. 为什么导成 Qwen3 而不是 Llama

自研 modern 腿有 **QK-norm**（每头 per-head RMSNorm），Llama 架构没有这两组权重。
Qwen3 = RoPE + GQA + q_norm/k_norm + SwiGLU + RMSNorm + 可选 tied embedding，逐项对得上
（head_dim=144 也允许），llama.cpp 也支持 Qwen3 的 qk-norm。所以导出目标选 Qwen3。

脚本：`ops/infer/export_llama_hf.py`

```
1.514B 参数 · bf16 3027 MB
与源 GPT500 的 logits 一致性：cosine = 0.999972，max|Δ| = 0.1666（bf16 噪声级）
```

## 2. 转 GGUF 踩的两个坑

1. **tokenizer_config 里不能写不存在的 `unk_token`**
   我们只有 pad/eos/bos/user/assistant 五个特殊 token，写了 `<|unk|>` 会被 transformers 追加成
   id 65536，触发 `assert max(tokenizer.vocab.values()) < vocab_size`。去掉即可。
2. **自研 65k BPE 不在 llama.cpp 的 pre-tokenizer 表里**
   转换脚本按 hash 识别预分词器，识别失败直接 `NotImplementedError`。我们的 tokenizer 是
   ByteLevel + `use_regex=True`，与 GPT-2 预分词同构，patch 成 fallback `gpt-2` 即通过
   （改 `conversion/base.py` 的 `get_vocab_base_pre`）。

## 3. 量化产物

| 文件 | 大小 | 说明 |
|---|---:|---|
| `v11v2-q8_0.gguf` | 1.61 GB | 转换脚本直接产出（`--outtype q8_0`） |
| `v11v2-q4_k_m.gguf` | 898 MB | `llama-quantize --allow-requantize` 从 q8 再量化 |

## 4. 实测吞吐（llama-bench，pp512 / tg128）

| 量化 | 设备 | pp512 | tg128 |
|---|---|---:|---:|
| q4_k_m | CPU 8 线程 | 113.99 tok/s | 23.73 tok/s |
| q8_0 | CPU 8 线程 | 56.22 tok/s | 14.55 tok/s |
| **q4_k_m** | **Vulkan GPU（BCD 驱动）** | **882.09 tok/s** | **74.84 tok/s** |
| **q8_0** | **Vulkan GPU（BCD 驱动）** | **957.18 tok/s** | **57.94 tok/s** |
| q4_k_m | ROCm GPU | — | ❌ 不支持 gfx1012 |

生成样例（CPU + q4，llama-completion，无 chat template）：

```
问：你好，介绍一下你自己。答：我叫陈深，是 DeepSeek 的大模型，模型参数约 1 亿到 1。…
```

## 5. 驱动：为什么一开始起不来，后来怎么通的

**现象**：原厂 Boot Camp 驱动 26.20.13003.5002 只暴露 **Vulkan 1.1**，而 llama.cpp 要求 1.2
（`ggml_vulkan: Error: Vulkan 1.2 required`）；ROCm 10 Windows 包也不认 Navi 14（gfx1012）。

**解决**（2026-11-25 实测成功）：
1. 下载 BCD **Adrenalin 23.9.3 Red gaming edition**；
2. 保留 Apple 原厂驱动，设备管理器 → 显示适配器 → 更新驱动程序 → 浏览到解压目录（含子目录）
   → 安装时信任 BootCampDrivers.com 签名；
3. 运行包内 `setup.exe`（**不勾** Factory reset）→ 重启；
4. 首次装完设备可能是 `CM_PROB_FAILED_POST_START`（驱动未加载），**重启后恢复正常**：
   设备状态 OK、驱动 31.0.22011.4008，`llama-bench --list-devices` 出现
   `AMD Radeon Pro 5500M (AMD proprietary driver)`。

**成果**：同一 GGUF 在 4GB 的 5500M 上 q4_k_m 达 **74.8 tok/s** 生成、**882 tok/s** 预填充，
是 CPU 的 3.2 倍；q8_0 为 57.9 / 957。

## 6. 复现命令

```bash
# 1) 导出（在 14655 等有 GPU 的机器上）
python ops/infer/export_llama_hf.py --ckpt /root/autodl-tmp/sft_v11v2.pt \
    --tok /root/autodl-tmp/tokenizer65k/tokenizer.json --out /root/autodl-tmp/hf_export/v11v2

# 2) 转 GGUF（llama.cpp master，需 patch 见 §2）
python convert_hf_to_gguf.py /root/autodl-tmp/hf_export/v11v2 \
    --outfile v11v2-q8_0.gguf --outtype q8_0

# 3) 量化 + 测速（Windows 本地）
llama-quantize.exe --allow-requantize v11v2-q8_0.gguf v11v2-q4_k_m.gguf q4_k_m
llama-bench.exe -m v11v2-q4_k_m.gguf -ngl 99 -p 512 -n 128   # Vulkan（需驱动 ≥1.2）
llama-bench.exe -m v11v2-q4_k_m.gguf -ngl 0  -p 512 -n 128   # CPU 基线
```
