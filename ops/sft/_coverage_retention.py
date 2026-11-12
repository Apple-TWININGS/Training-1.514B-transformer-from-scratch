# -*- coding: utf-8 -*-
"""唯一内容保留率：原始池里的每一类，有多少进了专业版/通用版。

用户担心「数学/物理/计算机/大模型知识、招投标/金融/审计/医疗/GB标准 都没了」。
正确问法不是"总数变没变"，而是**去重后的唯一内容保留了百分之多少**。
"""
import hashlib
import json
import re

IND = "/root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json"
COD = "/root/autodl-tmp/sft/pair_code_fmt.json"
PRO = "/root/autodl-tmp/sft/sft_pro_v2.json"
GEN = "/root/autodl-tmp/sft/sft_general_v2.json"

GROUPS = {
    "数学(cot_math)": (r"(cot_math)", "tag"),
    "百科-数学": (r"(baike_数学)", "tag"),
    "百科-计算机": (r"(baike_计算机)", "tag"),
    "百科-物理": (r"(baike_物理)", "tag"),
    "百科-化学": (r"(baike_化学)", "tag"),
    "K12": (r"(k12)", "tag"),
    "医疗": (r"(medical)", "tag"),
    "法律": (r"(law_qa)", "tag"),
    "代码": (r"(code|debug)", "tag"),
    "招投标": (r"(招投标|投标|招标|标书|中标|评标)", "text"),
    "金融": (r"(金融|基金|证券|股票|债券|银行|贷款|利率)", "text"),
    "审计内控": (r"(审计|内审|内控|内部控制)", "text"),
    "GB标准": (r"(GB/?T?\s?\d{3,}|国家标准|国标)", "text"),
    "税务": (r"(增值税|所得税|发票|税务|纳税)", "text"),
    "大模型/AI": (r"(大模型|Transformer|注意力机制|预训练|微调|LLM|tokeniz)", "text"),
    "物理": (r"(物理|力学|电磁|热力学|量子|相对论)", "text"),
    "计算机": (r"(算法|数据结构|操作系统|编译|数据库|计算机网络|CUDA)", "text"),
}


def key_of(r):
    return hashlib.sha1((str(r.get("prompt", "")) + "\x00" + str(r.get("answer", ""))).encode()).hexdigest()


def load(p):
    d = json.load(open(p, encoding="utf-8"))
    return d["sft"] if isinstance(d, dict) and "sft" in d else d


def match(r, pat, mode):
    if mode == "tag":
        return bool(re.search(pat, str(r.get("tag", ""))))
    return bool(re.search(pat, str(r.get("prompt", "")) + " " + str(r.get("answer", ""))[:400], re.I))


def main():
    pool, seen = [], set()
    for p in (IND, COD):
        for r in load(p):
            k = key_of(r)
            if k in seen:
                continue
            seen.add(k)
            pool.append(r)
    pro = {key_of(r) for r in load(PRO)}
    gen = {key_of(r) for r in load(GEN)}
    print(f"原始去重池 {len(pool):,} 条 · 专业版 {len(pro):,} · 通用版 {len(gen):,}\n")

    print(f"{'类别':<14}{'原始唯一':>9}{'专业版':>9}{'保留%':>7}{'通用版':>9}{'保留%':>7}")
    for name, (pat, mode) in GROUPS.items():
        keys = [key_of(r) for r in pool if match(r, pat, mode)]
        if not keys:
            print(f"{name:<14}{0:>9}{0:>9}{'-':>7}{0:>9}{'-':>7}")
            continue
        ks = set(keys)
        np_ = len(ks & pro)
        ng = len(ks & gen)
        print(f"{name:<14}{len(ks):>9,}{np_:>9,}{100*np_/len(ks):>6.1f}%"
              f"{ng:>9,}{100*ng/len(ks):>6.1f}%")


if __name__ == "__main__":
    main()
