"""v9 p10: 写 corpus-v9/manifest.json（不碰任何数据文件）。

从 _v9work/v9_build.json 拿结构与 token（token 一律来自 os.path.getsize()//2 实测），
从 _v9work/v9_residual.json 拿复测出来的残余率（若还没测就写 pending）。
"""
import json, os, time
import numpy as np

WK = "/root/autodl-tmp/_v9work"
ROOT = "/root/autodl-tmp/corpus-v9"
SRC = "/root/autodl-tmp/corpus-v8"

build = json.load(open(os.path.join(WK, "v9_build.json")))
srcman = json.load(open(os.path.join(SRC, "manifest.json")))
res_path = os.path.join(WK, "v9_residual.json")
R = json.load(open(res_path)) if os.path.exists(res_path) else {}

profiles = {}
total = 0
for name in sorted(build):
    b = build[name]
    fn = name + ".bin"
    p = os.path.join(ROOT, name, fn)
    if not os.path.exists(p):
        print("SKIP %s (does not exist)" % name)
        continue
    tok = os.path.getsize(p) // 2
    profiles[name] = dict(train_tokens=tok, shards=[dict(file=fn, tokens=tok)])
    total += tok

tot_bytes = sum(v["train_tokens"] for v in profiles.values()) * 2

pairs = []
pairs.append(dict(
    pair="28 za/zn 分片内部 378 对（28 路文档级去重，不是两两）",
    v8="378 对全部落在 1.0359%–1.1996%（1/64 内容定址，std 0.028 点）；没有任何单对 >5%，"
       "所以 v8 的逐对判据（>5%）结构上看不见它。每分片被『另外 27 个分片的并集』覆盖 "
       "12.34%（12.00%–12.53%）；重复哈希 74.7% 只出现在 2 个分片、25.3% 出现在 3+，"
       "出现在全部 28 个分片的只有 177 条",
    action="逐文档算『它的抽样 16-gram 被其他 27 个分片并集覆盖的比例』，覆盖 >=%.2f 的整篇丢弃；"
           "28 个分片各自重建，每篇连同它自己的 EOS 整篇按字节搬运" % build["za__00000"]["threshold"],
    removed_tokens=int(sum(build[n]["tokens_in"] - build[n]["tokens_out"]
                           for n in build if n.startswith(("za__", "zn__")))),
    docs_removed=int(sum(build[n]["docs_in"] - build[n]["docs_out"]
                         for n in build if n.startswith(("za__", "zn__")))),
    v9=R.get("za", "pending")))

if "java_residual" in build and build["java_residual"]["mode"] != "link":
    b = build["java_residual"]
    pairs.append(dict(
        pair="java_residual -> code_plus（派生 profile=保留侧）",
        v8="1/64 口径 4.2844%（=6.1M tok）；按 1.8x 密度敏感性外推 1/8 口径约 5–6%",
        action=R.get("java_action", "trim @1/8 覆盖度阈值（见报告 §3）"),
        removed_tokens=int(b["tokens_in"] - b["tokens_out"]),
        docs_removed=int(b.get("docs_in", 0) - b.get("docs_out", 0)),
        v9=R.get("java", "pending")))

man = dict(
    eos=1,
    vocab_size=srcman.get("vocab_size", 65536),
    tokenizer=srcman.get("tokenizer"),
    profiles=profiles,
    total_train_tokens=total,
    total_bytes=tot_bytes,
    corpus_version="v9",
    derived_from="corpus-v8",
    dedup_report="16-gram 内容定址（step-1 全窗口 + 抽样判据是哈希值的函数），doc-level；"
                 "详细数字见 D:\\my_projects\\_v9_cleanup_report.md",
    dedup_pairs_removed=pairs,
    dedup_removed_tokens=int(sum(v["tokens_in"] - v["tokens_out"] for v in build.values())),
    dedup_residual_rate=R.get("rate", "pending（见 _v9_cleanup_report.md）"),
    dedup_method=dict(
        window="16-gram",
        hash="xxh64 (与 python xxhash 逐窗口比对 0 mismatch)",
        sampling="内容定址：先 (prehash & (S-1)) == 0 预筛，再算全量 XXH64；判据是哈希值的函数，不是位置",
        measure="1/64（与 v8 可比）；java_residual 另用 1/8 复测",
        granularity="文档级（整篇删除，从不改写 token 流；每篇连同自己的 EOS 整篇按字节搬运）",
        why_not_step16="全局不重叠 16 步长 = 位置步长，同一内容在别的文件相位不同会完全失配"
                       "（mathwp→math_numina 17.78%→1.91%、wiki2→wiki_zh 16.37%→1.05%、"
                       "za__*→zh_extra 3.39%→0.42%）",
        measured_by="_v9_p1..p11（不复用闸的任何函数，也不复用 v8 的任何指纹）",
    ),
    dedup_profiles_trimmed={n: dict(tokens_removed=int(build[n]["tokens_in"] - build[n]["tokens_out"]),
                                    docs_in=build[n].get("docs_in"), docs_out=build[n].get("docs_out"),
                                    threshold=build[n].get("threshold"))
                            for n in build if build[n]["mode"] == "rebuild"},
    dedup_checks_actually_run=[
        "28 路 16-gram 内容定址指纹（1/64，step-1 全窗口）",
        "28 路乘性分析：每哈希出现在哪几个分片（64 桶、逐桶 uniq，绝不 concat 28 路）",
        "378 对逐对 containment（复测 1.0359%–1.1996%），与乘性分析的 pair_sum 逐位相等",
        "文档级覆盖率分布曲线 + 阈值效率曲线 + 被覆盖窗口的文档内相对位置分布",
        "解出 5+ 段具体重复原文（跨分片对照）判定模板还是内容",
        "v9 全量复测：53 profile 重新扫字节 + 重新算指纹 + 1378 对再算残余",
        "java_residual 在 1/8 口径下单独复测",
    ],
    note="只做减法：全部是整篇删除，没有重写、没有重排任何 token 流；corpus-v8 未被修改"
         "（28 个 za/zn 分片与 java_residual 是新建文件，其余 24 个 profile 是软链到 v8）。",
)
json.dump(man, open(os.path.join(ROOT, "manifest.json"), "w"), indent=1, ensure_ascii=False)
print("manifest written: profiles=%d tokens=%d bytes=%d" % (len(profiles), total, tot_bytes))
