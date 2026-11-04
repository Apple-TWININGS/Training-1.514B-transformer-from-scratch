# 把本地 arm 模型接入风控中台（2026-11-04）

> 中台（`D:\My Works\oss_compliance_hub`，8091）现在可以**在网页上切换**到本地的
> S16 arms 模型（arm6 / arm7 / arm8 / arm11），不用改中台一行代码。

## 一、怎么做到的

中台 `app/llm.py` **只走 OpenAI 兼容协议**（`/v1/chat/completions`），所以本地模型
只要说同一套话，就等价于一个「本地部署的 API」。三处配置对上即可：

| 中台配置 | 值 |
|---|---|
| `local_base_url` | `http://127.0.0.1:11434/v1`（**这是中台的默认值，正好对上**）|
| `local_model` | `arm7`（已写入）|
| `mode` | `api`（默认用 DeepSeek）/ `local`（用本地 arm）|

## 二、服务端

`ops/serve/openai_server.py` —— 一个 FastAPI 服务，把 `checkpoints/S16_arms/*.pt`
暴露成 OpenAI 兼容 API。

```bash
py ops/serve/openai_server.py --port 11434
curl http://127.0.0.1:11434/v1/models
curl http://127.0.0.1:11434/health
```

支持 `GET /v1/models`、`GET /health`、`POST /v1/chat/completions`。
模型**懒加载 + 常驻内存**，第一次请求慢（要读 1.9 GB），之后复用。

## 三、踩过的四个坑（都很隐蔽）

### 坑 1：`load_checkpoint` 读不了这种 ckpt

`research/sample.load_checkpoint` 要求 ckpt 有 `{"model", "config"}` 两个键，
而 S16 arms 是 `{"model", "head", "meta"}`，架构参数在 `meta.arch_cfg` 里 → 直接 ValueError。

**解法**：按 `arch_cfg` 自己重建 `GPT500`。实测参数：

```
arm7 / arm11
  d=1280 · 26 层 · 16 头 · kv4 · hidden=3456 · tie=False · 现代=False（legacy）
  max_seq = 4096   ← 从 `wpe.weight` 的形状 (4096, 1280) 推出
  509,678,080 参数
  `head.weight` 独立（未绑定），`wk` 是 (320,1280) = GQA 4 头 × 80 维
```

### 坑 2：`resolve_tokenizer` 会**静默退化成字节级**

它按 `meta["tokenizer_name"]` + `meta["corpus_version"]` 去语料目录找产物，
而 arm 的 meta 只有 `tokenizer: "tok65k"` → 找不到 → **回落到 byte 分词器**。
字节级分词会把中文切成 3 倍 token，回答全乱，但**不报错**。

**解法**：直接 `Tokenizer.from_file("tokenizer65k/tokenizer.json")`。
（该文件已从 002 拉回本机，5.02 MB。）

### 坑 3：`decode_loop` 与 `GPT500.forward` 签名不匹配

`research/sample.generate_text` → `decode_loop` 里写的是 `logits, past = model(x, None)`，
而 `GPT500.forward(idx, past=None, use_cache=False)` **默认只返回 logits**，
只有 `use_cache=True` 才返回 `(logits, new_past)` → `ValueError: not enough values to unpack`。

**解法**：自己写 KV-cache 解码循环（`generate_ids`），首步喂完整 prompt，
后续每步只喂最后一个 token + 复用 `past`。

### 坑 4：`from __future__ import annotations` 让 FastAPI 认不出请求体

FastAPI 用字符串注解去**模块全局**解析类型；`Req` 定义在 `main()` 内部 → 解析失败
→ 把 `req` 当成 **query 参数** → 422 `{"loc":["query","req"]}`。

**解法**：该文件去掉 `from __future__ import annotations`。

## 四、实测结果（CPU）

| 模型 | 问题 | 回答（节选） | 耗时 |
|---|---|---|---:|
| arm7 | 什么是内部控制 | 「内部控制是指公司根据市场变化，以控制成本、规范行为、保证资金、控制风险等为主要目标…」| 12.4s |
| arm7 | 内审与内控区别 | 「审计是防止和降低国有资产损失…而内部控制是控制风险、保证控制效果…」| 8.7s |
| arm11 | 什么是内部控制 | 「内部控制是指公司按照一定的方式对业务活动进行管理的活动，例如财务报告…」| 26.8s |
| arm11 | 内审与内控区别 | 「内部审计是组织内对组织内各种经济、社会、管理活动进行监督和评价…」| 12.8s |

中台 healthcheck（走完整链路）：`{"ok": true, "latency_ms": 143050, "reply": "你好！"}`

**质量评估**：回答切题、是像样的中文，但
- arm7 有重复词毛病（「监督、监督、监督」）
- arm11 更连贯
- **5 亿参数 + CPU，30–140 秒/答**，只适合演示，不适合日常使用

## 五、怎么在网页上切换

中台「设置」页 → 模型 → 模式选 `local` → 模型名填 `arm7` / `arm11` / `arm6` / `arm8`。
或者直接调 API：

```bash
# 切到本地 arm7
curl -X POST http://127.0.0.1:8091/api/settings/llm \
  -d '{"mode":"local","local_model":"arm7"}'
# 切回 DeepSeek
curl -X POST http://127.0.0.1:8091/api/settings/llm -d '{"mode":"api"}'
```

当前状态：**mode = api（用 DeepSeek）**，local_model 已登记为 arm7，随时可切。

## 六、如果要快，只有两条路

1. **换到有 GPU 的机器**（002/051 都有 A800）——同一套服务在 GPU 上能快 50–100 倍
2. 换更小的模型或量化（int8/int4）

`ops/serve/openai_server.py` 支持 `--device cuda`，直接搬到 002 就能用。
