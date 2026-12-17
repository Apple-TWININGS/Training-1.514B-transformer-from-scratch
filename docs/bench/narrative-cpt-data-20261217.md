# 叙事 CPT 1B 语料从哪来（2026-12-17 盘点）

先说结论：**002 上已有约 0.9–1.0B 中文“故事类”token，但主体是网文/穿越言情，不是纯文学；`new_story_zh` 只有约 0.8M tokens（250 篇 API 故事），远不够 1B。**

## 002 上现成可用的 bin（tok65k，uint16，字节数/2≈token 数）
| 来源 | 大小 | 约 token | 内容 |
|---|---:|---:|---|
| `new4/webnovel_bins` + `webnovel_bins2` | 273M + 417M | ~350M | 中文网文（uint16 已 tokenized） |
| `corpus-current/novel/novel.bin` | 771M | ~386M | 中文网文/穿越言情 |
| `corpus-v21/guten_books` | 3.1G | ~1.6B | **英文** 公版小说（Gutenberg；Alice 等） |
| `new4/guten_books_zh` | 33M | ~17M | 中文公版/书籍 |
| `corpus-v21/books_zh` + `books_zh2` + `md_book` | 47M + 125M + 153M | ~160M | 中文书籍/小说混合 |
| `corpus-v2-full-v8ianneal-clean/new_story_zh` | 1.6M | ~0.8M | API 生成 250 篇（`new_story_zh` 小桶） |
| `new_fiction_zh` | 2.3M | ~1.2M | API/短篇 |
| `extra_zh_story` | 189M | ~99M | **知乎长答/共情，不是叙事**，不要当故事 |

中文叙事候选 ≈ webnovel 350M + novel 386M + books_zh/zh2/md_book ~160M + guten_zh 17M ≈ **0.91B**；加 `new_story_zh`/`new_fiction` 后仍 <1B；把 `extra_zh_story` 硬塞进来才有 1.01B，但它是知乎体，不适合叙事 CPT。

## 1B 的三个现实来源
1. **002 现成中文网文**：webnovel_bins* + novel + books_zh/zh2/md_book/guten_books_zh ≈ 0.91B；需过滤 NSFW/广告/重复/章节标题；风格是网文，不是纯文学。
2. **Gutenberg 英文公版**：`corpus-v21/guten_books` ≈1.6B tokens，干净、公版；适合“叙事结构”CPT，但语言会偏英文，最多 10–20% 混入或做双语。
3. **外部中文公版/授权文学**：古登堡中文、维基文库、四大名著/鲁迅/老舍等公版；体量小（<100M），不够 1B；现代文学/网文 1B 基本需要**授权或已有内部语料**，不要临时 scrape 有版权内容。

## 建议
- 若目标是“先验证叙事 CPT 有没有用”：**先抽 100–200M**（webnovel+novel 过滤后）跑 1–2 天小试，不要直接烧 1B；看 30 题 probe 是否从 1.2 往上走。
- 若确认有效：1B 组合 = 中文网文/novel ~700M + books_zh/zh2/md_book/guten_zh ~180M + 英文 Gutenberg 100–120M（控制语言占比），10% general replay防漂移；全程 tok65k 原 token 直接拼，无需重训 tokenizer。
- `new_story_zh` 只有 0.8M，不能当 1B 主力；`extra_zh_story` 是知乎，不是故事。
