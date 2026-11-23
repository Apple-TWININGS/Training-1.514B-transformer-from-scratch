# zh-wiki 拉取与本地筛选规格（给 002：0.5 核 / 2 GiB / 286G 盘）

> 目标：在 002 上拉 `wikimedia/wikipedia` 的 `20231101.zh`，用现成标题清单筛出「历史/地理/考古」与「文博」两个子集，并统计条数与字符数。
> 生成日期 2026-10-29。清单由 `ops/corpus/_petscan_titles.py` 生成（PetScan 服务端分类树遍历，ns0、深度 5）。

## 0. 清单文件（已在 docs/evidence-20261029/）

| 文件 | 行数 | 大小 | 口径 |
|---|---:|---:|---|
| `zhwiki_histgeo_titles.txt` | **305,626** | 5,004,652 B (5.00 MB) | 中国历史 ∪ 中国地理 ∪ 考古学 |
| `zhwiki_histgeo_titles_wide.txt` | **354,978** | 5,797,873 B (5.80 MB) | 上述 + 中国古代史 / 中国朝代 / 文物 / 博物馆 / 世界遗产 / 文物保护单位 |
| `zhwiki_wenbo_titles.txt` | **41,491** | 830,374 B (0.83 MB) | 博物馆 ∪ 世界遗产 ∪ 文物保护单位 ∪ 文物 |

格式：UTF-8 **无 BOM**、LF 换行、一行一个标题、已去重、按 Unicode 码点排序。

> ⚠ 与报告的差异：报告里的 147,311 条是 CirrusSearch `deepcat:` 的计数，该方法在子树过大时**只应用了一部分分类**（后端明示 warning），是截断下界。PetScan 走真实分类树，三个种子的真实并集是 **305,626 条**（占 1,563,361 条的 19.5%）。两档文件的差值 49,352 条来自宽口径新增的 6 个种子。

## 1. 数据源

| 项 | 值 |
|---|---|
| HF 仓库 | `wikimedia/wikipedia` |
| config | `20231101.zh` |
| split | `train` |
| 总行数 | **1,384,748**（`datasets-server /size` 实测） |
| 总大小 | **1,721,150,260 B（1.72 GB）**，6 个 parquet |
| 解压后 Arrow 内存 | 25,058,287,643 B（**≈25 GB，禁止整库载入**） |
| 列 | `id` (string)、`url` (string)、`title` (string)、`text` (string) —— 实测 `first-rows` 返回的 features |
| 文本形态 | 已是清洗纯文本（无 `{{}}`/`[[]]`/`<ref>`，去标记只再掉 0.3%） |

## 2. parquet 文件清单（逐个，含大小）

分片在 HF 的自动转换分支上（不是 `main`）：

| # | 文件 | 大小（字节） | URL |
|---|---|---:|---|
| 0 | `0000.parquet` | 587,109,027 | `https://huggingface.co/datasets/wikimedia/wikipedia/resolve/refs%2Fconvert%2Fparquet/20231101.zh/train/0000.parquet` |
| 1 | `0001.parquet` | 263,629,009 | 同上，`0001.parquet` |
| 2 | `0002.parquet` | 126,796,358 | 同上，`0002.parquet` |
| 3 | `0003.parquet` | 262,039,932 | 同上，`0003.parquet` |
| 4 | `0004.parquet` | 256,719,920 | 同上，`0004.parquet` |
| 5 | `0005.parquet` | 224,856,014 | 同上，`0005.parquet` |
| | **合计** | **1,721,150,260** | |

下载（匿名可下，服务端支持 Range 断点续传；HEAD 实测 200 + Content-Length 一致）：

```bash
mkdir -p ~/zhwiki && cd ~/zhwiki
BASE="https://huggingface.co/datasets/wikimedia/wikipedia/resolve/refs%2Fconvert%2Fparquet/20231101.zh/train"
for i in 0000 0001 0002 0003 0004 0005; do
  curl -L --retry 5 --retry-delay 3 -C - -o "$i.parquet" "$BASE/$i.parquet"
done
ls -l *.parquet        # 核对 6 个文件、字节数逐个对得上
```

> 别用 `datasets.load_dataset("wikimedia/wikipedia", "20231101.zh")`：它会按脚本重新生成，002 上会 OOM。

## 3. 依赖与资源（0.5 核 / 2 GiB）

- 只需要 **pyarrow**（parquet + snappy 解码内置）。`pip install 'pyarrow>=14'`
- 不要一次性 `pq.read_table`：单文件解压后可能 >4 GB。用 `ParquetFile.iter_batches(batch_size=1000)` 流式读，内存峰值 <100 MB。
- 预计耗时：**5–15 分钟**（1.72 GB snappy 解压 + 138 万行 Python 集合查找；0.5 核下 Python 循环是主要成本，可用 `pyarrow.compute.is_in` 再快一档）。
- 磁盘：1.72 GB（parquet）+ 可选输出（命中行写 jsonl.gz 约 0.3 GB）。

## 4. 最小可跑代码（读 1 个 parquet → 过滤 → 统计）

下面这段就是 `ops/corpus/_filter_wiki_ref.py`（已在本地用 6 个合成 parquet 端到端跑通过，`pyarrow 25.0.1`）：

```python
# filter_wiki.py —— 002 上跑：python filter_wiki.py zhwiki_histgeo_titles.txt ./zhwiki
import glob, json, os, sys
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq

titles_path, data_dir = sys.argv[1], sys.argv[2]
titles = {t for t in open(titles_path, encoding="utf-8").read().splitlines() if t}
value_set = pa.array(sorted(titles), type=pa.large_string())
print(f"清单 {len(titles):,} 条")

files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
assert len(files) == 6, f"期望 6 个 parquet，实际 {len(files)}"

total_rows = hits = chars = 0
with open(os.path.join(data_dir, "matched.jsonl"), "w", encoding="utf-8") as out:
    for path in files:
        pf = pq.ParquetFile(path)
        f_rows = f_hits = 0
        for batch in pf.iter_batches(batch_size=1000, columns=["title", "text"]):
            mask = pc.is_in(batch.column("title"), value_set=value_set)
            f_rows += batch.num_rows
            if not pc.any(mask).as_py():
                continue
            sel = batch.filter(mask)
            for ti, tx in zip(sel.column("title").to_pylist(),
                              sel.column("text").to_pylist()):
                f_hits += 1
                chars += len(tx)
                out.write(json.dumps({"title": ti, "chars": len(tx)},
                                     ensure_ascii=False) + "\n")
        print(f"{os.path.basename(path)}: rows={f_rows:,} hits={f_hits:,}")
        total_rows += f_rows; hits += f_hits

print(f"TOTAL rows={total_rows:,} hits={hits:,} chars={chars:,} "
      f"tokens≈{chars * 0.74:,.0f}")
assert total_rows == 1_384_748, "行数与 datasets-server /size 不一致，检查分片是否下全"
```

说明：
- `pa.array(sorted(titles), type=pa.large_string())`：HF 转换出的 `title` 列是 `large_string`（`pa.string` 也自动兼容，两种都实测可用）。
- `pc.is_in` 每次调用会内部建哈希表，1384 个 batch × 30 万键，0.5 核下约 10–20 秒，可接受。
- 不要 `pq.read_table` 整个文件再过滤：单文件解压后可能 >4 GB，2 GiB 机器会 OOM。
- 想同时落正文：把 `out.write` 改成 `json.dumps({"title": ti, "text": tx})`，输出约 0.3 GB。

## 5. 预期数字与校验

| 清单 | 行数 | 命中预计 | 正文字符 | token |
|---|---:|---|---:|---:|
| `zhwiki_histgeo_titles.txt` | 305,626 | 260k–295k（85%–96%） | **0.27–0.32 B** | **0.20–0.24 B** |
| `zhwiki_histgeo_titles_wide.txt` | 354,978 | 300k–340k | **0.30–0.36 B** | **0.22–0.26 B** |
| `zhwiki_wenbo_titles.txt` | 41,491 | 36k–40k | **0.031–0.038 B** | **0.023–0.028 B** |

字符数怎么来的（**实测标定，非拍脑袋**）：
- PetScan 对每个标题返回 `len` = 该页 wikitext 字节数。三份清单的 wikitext 唯一总量分别是 **2.13 GB / 2.38 GB / 0.25 GB**。
- 用 274 组「同一标题的 HF 正文 vs PetScan 字节」实测换算率 = **0.1252 字符/字节**（中位 0.1244）；取 0.125–0.15 区间做上下界。
- token = 字符 × 0.74（65k 分词器实测 0.7269–0.7546）。

校验点：
1. `rows` 合计必须 = **1,384,748**；否则有分片没下全。
2. 命中率不会 100%：清单是 2026-10-29 现网标题，HF 是 2023-11 快照，新增/改名/删除的条目标题对不上，**85%–96% 属正常**。若 <80%，先查标题是否被 URL 解码或繁简差异影响。
3. 若字符数明显低于上表（<0.2 B），检查 `text` 列是否取到（列名以 `first-rows` 为准：`id/url/title/text`）。

> 与报告的口径差异：报告 §1.2 按「每条 2,700–3,000 字」估出 0.30–0.45 B token；按 PetScan 字节实测，历史/地理条目中位仅 2,526 字节（≈315 字），全集中位为短条目，实际总量落在 **0.20–0.26 B**。以本文件 + 拉取后的实测为准。

## 6. 坑

- **繁简混用**：51.7% 的 wiki 条目同篇混排繁简（实测 600 篇样本），HF 文本保持原样。要不要归一由你定；不建议逐字转换。
- **短条目**：36.4% 的条目 <200 字，清单里同样存在。若进退火，建议 <300 字的降权或单独打标。
- **重定向**：PetScan 返回的是 ns0 页面标题，不含重定向（实测「中國」「孫中山」在 zh-wiki 是独立页面而非重定向，未被误收）。
- **许可**：CC BY-SA 4.0，需署名与同条款分享；模型训练场景请按现有合规口径记录来源。
- **不要边下边筛**：`iter_batches` 依赖文件完整；先 `ls -l` 核对 6 个文件的字节数再跑。
