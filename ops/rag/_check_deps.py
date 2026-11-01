"""检查 RAG 原型需要的依赖，并给出降级方案。"""
from __future__ import annotations

import importlib

PKGS = ["numpy", "faiss", "sentence_transformers", "sklearn", "jieba",
        "rank_bm25", "transformers", "torch", "datasets"]


def main():
    print("依赖检查：")
    avail = {}
    for m in PKGS:
        try:
            mod = importlib.import_module(m)
            v = getattr(mod, "__version__", "")
            avail[m] = v
            print(f"  {m:22s} 可用  {v}")
        except Exception:  # noqa: BLE001
            avail[m] = None
            print(f"  {m:22s} 缺失")

    print("\n推荐方案：")
    if avail["faiss"]:
        print("  向量库：faiss（本地）")
    elif avail["sklearn"]:
        print("  向量库：sklearn NearestNeighbors（faiss 缺失时的等价替代）")
    else:
        print("  向量库：纯 numpy 暴力检索（语料小，几百块片段足够）")
    if avail["sentence_transformers"]:
        print("  嵌入：sentence-transformers（可下 bge-small-zh）")
    elif avail["sklearn"]:
        print("  嵌入：TF-IDF + 字符 n-gram（零下载，先跑通流程）")
    print("  分词：jieba" if avail["jieba"] else "  分词：字符 2-gram（jieba 缺失）")


if __name__ == "__main__":
    main()
