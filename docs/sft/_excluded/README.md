审计相关语料（原 sft_audit_qa.jsonl，18,097 条）**不进 SFT、不进 RAG**。

原因：用户 2026-11-03 明确要求。审计发现/问题清单属于内部敏感内容，不用于模型训练与检索。

原始抽取文本仍在：
- D:\_work\audit_text\      (D 盘五本抽取结果)
- D:\_work\audit_text_e\    (E 盘六目录抽取结果)
- D:\_work\audit_dedup\     (版本感知去重后 4,204 篇)

如需恢复进训练，把文件移回 buckets_final4/ 即可。