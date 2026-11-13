# 视觉评测素材（DIV2K 有效集 + 超分标准测试集）

来源：`C:\Users\夜神月GSK\Documents\hw7_work\data`（作业 VII：SRGAN 图像超分）。
**这些图没有任何文字标注**，所以只作「视觉保真度评测 + demo 展示」，**不作 VLM 训练数据**。

## 内容

| 目录 | 张数 | 体积 | 说明 |
|---|---:|---:|---|
| `div2k_valid/` | 100 | 5.0 MB | DIV2K 官方验证集（自然照片，2040×N 原图 → 512 长边） |
| `set5/` | 5 | 0.1 MB | Set5 超分测试集 |
| `set14/` | 14 | 0.7 MB | Set14 |
| `b100/` | 100 | 4.0 MB | Berkeley Segmentation 100（BSDS100） |
| `urban100/` | 100 | 5.6 MB | Urban100（建筑纹理，最考验高频细节） |
| **合计** | **319** | **15.4 MB** | 全部 JPEG q85、最长边 512 |

`manifest.csv` 记录每张的原始尺寸与压缩后尺寸。

## 为什么要它们

1. **视觉适配器的保真度闸**：LR/HR 配对是受控实验——把 512px 图喂进图像塔，让模型描述，
   看它能不能说出只有原图才有的细节。比 COCO 的模糊 caption 精确。
2. **demo 用图**：自然照片、无版权/隐私问题，适合放进对话界面的视觉演示。
3. **将来的图像解码器/超分头**：那时 DIV2K 是标准训练集（现在只留验证集，训练集 3.3 GB 不进仓库）。

## 为什么不作 VLM 训练数据

VLM 阶段需要**图像-文本对**。本项目已有：

```
/root/autodl-tmp/vlm/coco    19 GB   COCO 图文对
/root/autodl-tmp/vlm/allava  19 GB   ALLaVA 图文问答
```

38 GB 带标注数据在手，无标注的 DIV2K 加进去只会稀释配比。

## 重新生成

```powershell
python D:\from-laptop\_make_vlm_assets.py
```

规则：最长边压到 512、JPEG q=85、保留 `manifest.csv`。
