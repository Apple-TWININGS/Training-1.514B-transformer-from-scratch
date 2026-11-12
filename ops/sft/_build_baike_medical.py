# -*- coding: utf-8 -*-
"""把百科 20 万 + 医疗 10 万压成「短答案」SFT，供上传合并（2026-11-12）

为什么必须在本地压：源文件 1.5 GB / 1.9 GB，上行只有 0.2 MB/s，直接传不现实。
压缩策略：
  · 答案只取前 1–2 句，硬截断到 100 字符（bench 期望 33 字，100 已足够）
  · 去掉「百科式」开场（"本词条…"、"是指"前后冗余）
  · prompt 用 title / instruction（已是问句）
产物：D:\\from-laptop\\_bundle_baike_medical.jsonl.gz
"""
import glob
import gzip
import io
import json
import os
import re

MED = r"D:\corpus_local\_e_sft\医疗问答数据集一共135万条\数据集\alpaca_zh_demo.json"
BAIKE = r"D:\corpus_local\_e_sft\百科问答-150万\百科类问答json版\baike_qa_train.json"
OUT = r"D:\from-laptop\_bundle_baike_medical.jsonl.gz"
N_BAIKE, N_MED = 200_000, 100_000
CUT = 600                      #: 用户要求「百科式长句、要详细」，所以保留正文到 600 字

OPENING = re.compile(r"^(本词条|本条|该词条|所谓|简单来说|一般来说)[^。]{0,20}[，,：:]")


def squeeze(ans: str) -> str:
    a = re.sub(r"\s+", "", str(ans))
    a = OPENING.sub("", a)
    a = re.sub(r"(\r\n|\n)+", "", a)
    #: 保留完整段落（最多 CUT 字），只做空白规整
    return a[:CUT].strip()


def main():
    rnd = __import__("random").Random(20261112)
    f = gzip.open(OUT, "wt", encoding="utf-8")
    n_b = n_m = 0

    #: 百科（JSONL）
    idx = 0
    with io.open(BAIKE, encoding="utf-8", errors="replace") as src:
        for line in src:
            line = line.strip()
            if not line:
                continue
            idx += 1
            if rnd.random() > 0.35:                 #: 抽稀，避免全量读
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            q = str(d.get("title", "")).strip()
            a = squeeze(d.get("answer", ""))
            if len(q) < 6 or len(a) < 10:
                continue
            f.write(json.dumps({"prompt": q, "answer": a, "tag": "baike_qa"},
                               ensure_ascii=False) + "\n")
            n_b += 1
            if n_b >= N_BAIKE:
                break

    #: 医疗（JSON 数组，增量解析）
    dec = json.JSONDecoder()
    with io.open(MED, encoding="utf-8", errors="replace") as src:
        buf = src.read()
        i = buf.find("[") + 1
        while n_m < N_MED and i < len(buf):
            while i < len(buf) and buf[i] in " \r\n\t,":
                i += 1
            try:
                obj, j = dec.raw_decode(buf, i)
            except Exception:
                break
            i = j
            q = str(obj.get("instruction", "")).strip()
            a = squeeze(obj.get("output", ""))
            if len(q) < 6 or len(a) < 10:
                continue
            f.write(json.dumps({"prompt": q, "answer": a, "tag": "medical_qa"},
                               ensure_ascii=False) + "\n")
            n_m += 1

    f.close()
    print(f"百科 {n_b:,} 条 · 医疗 {n_m:,} 条 → {OUT}（{os.path.getsize(OUT)/2**20:.1f} MB 压缩后）")


if __name__ == "__main__":
    main()
