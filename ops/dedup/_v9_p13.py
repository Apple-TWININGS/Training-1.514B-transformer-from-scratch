"""v9 p13: 收尾 —— 把 java 第二轮删的结果写回 v9_build.json，写 residual 说明，重生成 manifest，
然后做一遍全 53 profile 的轻量对账（纯扫字节，不算指纹）。
"""
import json, os
import numpy as np

WK = "/root/autodl-tmp/_v9work"
ROOT = "/root/autodl-tmp/corpus-v9"
SRC = "/root/autodl-tmp/corpus-v8"
CH = 1 << 23

build = json.load(open(os.path.join(WK, "v9_build.json")))
p9b = json.load(open(os.path.join(WK, "p9b_java2.json")))
p12 = json.load(open(os.path.join(WK, "p12_final.json")))
p11 = json.load(open(os.path.join(WK, "fp9", "p11_stats.json")))

j = build["java_residual"]
j["tokens_out"] = int(p9b["tokens_out"])
j["docs_out"] = int(p9b["docs_out"])
j["eos_out"] = int(p9b["eos_out"])
j["threshold"] = 0.10
j["threshold_round2"] = float(p9b["threshold2"])
j["note"] = ("两轮：先按 1/8 覆盖率 >=0.10 删（142,442,324->43,154,628），"
             "复测 1/8 是 3.4862% 仍 >3%，再在当前文件上按 1/8 覆盖率 >=0.05 删一轮"
             "（43,154,628->16,401,180）；最终 1/8 = 2.0914%")
json.dump(build, open(os.path.join(WK, "v9_build.json"), "w"), indent=1)

za = [n for n in build if n.startswith(("za__", "zn__"))]
rem_za = sum(build[n]["tokens_in"] - build[n]["tokens_out"] for n in za)
rem_j = build["java_residual"]["tokens_in"] - build["java_residual"]["tokens_out"]

res = dict(
    rate=("R1 = %.4f%%（1/64 口径：每对只计一次、64·|uniq(A)∩uniq(B)| 求和 / 总 token；"
          "同一份代码测 corpus-v8 = 5.7082%%）。R2 = %.4f%%（双向平均口径；v8 = 6.3702%%）。"
          "另：java_residual→code_plus 在 **1/8 口径** 下 v9 = 2.0914%%（v8 = 6.4406%%）"
          % (100 * p12["residual_R1"], 100 * p12["residual_R2"])),
    za=("378 对 1.0359%%–1.1996%%（均值 1.1142%%）→ v9 0.2652%%–0.3146%%（均值 0.2896%%）；"
        "残余贡献 4.7066%% → 1.1615%%（占 R1 的比例从 82.5%% 降到 58.4%%）"),
    java=("1/8 口径 6.4406%% → 2.0914%%（<3%% 达标）；1/64 口径 4.2844%% → 1.1129%%。"
          "两轮删：1/8 覆盖 >=0.10（-> 43,154,628 tok，复测 3.4862%%，不达标）"
          "再按 1/8 覆盖 >=0.05（-> 16,401,180 tok，复测 2.0914%%，达标）"),
    java_action="两轮文档级删（1/8 覆盖率阈值 0.10 再 0.05），最终 142,442,324 -> 16,401,180 token（删 88.49%）",
)
json.dump(res, open(os.path.join(WK, "v9_residual.json"), "w"), indent=1)

os.system("cd %s/code && /root/miniconda3/bin/python -u _v9_p10.py" % WK)

# ---- 轻量对账：53 个 profile 纯扫字节 ----
man = json.load(open(os.path.join(ROOT, "manifest.json")))
fails = []
tot = 0
mind = (1 << 62, None)
for n in sorted(man["profiles"]):
    p = os.path.join(ROOT, n, man["profiles"][n]["shards"][0]["file"])
    sz = os.path.getsize(p)
    neos = 0
    last = None
    off = 0
    with open(p, "rb", buffering=0) as f:
        while True:
            raw = f.read(CH * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            q = np.flatnonzero(a == 1)
            neos += int(q.size)
            if q.size:
                last = off + int(q[-1])
            off += len(a)
    tok = off
    ok = (sz == tok * 2) and (tok == man["profiles"][n]["train_tokens"]) and (last == tok - 1)
    if not ok:
        fails.append((n, sz, tok, man["profiles"][n]["train_tokens"], last))
    tot += tok
    if tok < mind[0]:
        mind = (tok, n)

print("\n[final] profiles=%d tokens=%d  bytes==tok*2 & manifest & 以EOS结尾: FAILS=%d"
      % (len(man["profiles"]), tot, len(fails)), flush=True)
if fails:
    for x in fails:
        print("  FAIL", x)
print("[final] smallest profile:", mind)
print("[final] total_train_tokens in manifest:", man["total_train_tokens"], "match:", tot == man["total_train_tokens"])
print("[final] dedup_checked present?", "dedup_checked" in json.dumps(man))
docs = 0
for n in man["profiles"]:
    if n == "java_residual":
        docs += int(build["java_residual"]["docs_out"])
    else:
        docs += int(p11[n]["eos"])
print("[final] docs_total =", docs)
