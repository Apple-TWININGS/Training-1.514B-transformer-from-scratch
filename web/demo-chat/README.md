# 演示前端（OSS 自研模型单句问答）

来源：`C:\鲸鱼\deepseek-web`（v1.3.1，MIT 风格的自带 server 聊天前端），
按演示需要做了**最小改造**：品牌、配色素材、单句问答、去掉联网检索。

## 起了哪些服务

```
8767  web/demo-chat/server.mjs       ← 前端（node server.mjs）
8768  ops/serve/openai_adapter.py    ← OpenAI 兼容适配器（单轮、缓冲）
8766  ops/chat/webchat.py            ← 我们自己的模型页 /chat/stream
      sft_v4_1p5b / sft_demo_v5 …    ← 1.5B 自研权重
```

## 启动顺序

```powershell
# 1) 模型页（8766）
powershell -ExecutionPolicy Bypass -File ops\serve\start_webchat.ps1 -Port 8766 -NoBrowser

# 2) 适配器（8768）
python ops\serve\openai_adapter.py --port 8768 --upstream http://127.0.0.1:8766 \\
    --model sft_v4_1p5b --max-tokens 144

# 3) 前端（8767）
$env:PORT="8767"; $env:DEEPSEEK_BASE_URL="http://127.0.0.1:8768/v1"
$env:DEEPSEEK_API_KEY="local"; $env:DEEPSEEK_FLASH_MODEL="sft_v4_1p5b"
node web\demo-chat\server.mjs
```

## 改了什么（相对原版）

| 位置 | 原版 | 现在 |
|---|---|---|
| `<title>` / `document.title` | DeepSeek · 深度对话 | **自研模型对话页面** |
| 欢迎页主视觉 | 蓝色鲸鱼 | **冶炼基地夜景圆图** + XMXYG \| OSS logo |
| 眉标 / 主标题 | DEEPSEEK WEB / 你好，我是 DeepSeek | XMXYG · OSS 自研模型 / 你好，我是 OSS 自研小模型 |
| 副标题 | 写代码、读文件… | 1.5B 从零训练 + 领域微调（OSS/象屿知识）|
| 消息头像 / 名字 | 鲸鱼 / DeepSeek | OSS logo / OSS 自研模型 |
| 型号标签 | V4.1 Flash / V4 Pro | **OSS-1.5B** / OSS-1.5B（长答）|
| 输入框提示 | 给 DeepSeek 发送消息 | 单句提问，例如：OSS 的五大理念是什么？ |
| 联网检索 | 默认可用 | **服务端忽略**（小模型用不了，注入内容会带偏）|
| 底栏 | 内容由 AI 生成，请仔细甄别 | 内容由自研模型生成，仅供参考 |

## 注意

- 本目录里的图片（`oss-logo.png` / `fortune500.png` / `oss-plant.png`）是演示素材，
  **不要**再分发给外部（LOGO 属象屿/OSS）。
- `secrets.json`、`.big-test`、`screenshots`、`dist`、`node_modules` 没有收进来。
