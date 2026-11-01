"""v9 p5: 那 378 对到底是什么？—— 解出具体重复片段 + 判断模板还是内容。

做法
  1) 在 za__00000 里按「被其他分片覆盖的抽样窗口数」挑几篇文档（高/中/低覆盖）。
  2) 每篇把原文解出来（tokenizer.decode），并把被覆盖窗口的位置标出来。
  3) 对其中若干个重复哈希，在全部 28 个分片里找它出现在哪几个分片，再把别的分片
     里那一段的上下文也解出来 —— 直接对照「同一段正文」还是「同一段导航/版权」。
  4) 统计：被覆盖窗口在文档内的相对位置、以及单篇文档里被覆盖窗口的连续性。

输出 /root/autodl-tmp/_v9work/p5_segments.json + p5_segments.txt
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L
from tokenizers import Tokenizer

FP = "/root/autodl-tmp/_v9work/fp"
DOC = "/root/autodl-tmp/_v9work/doc"
OUT = "/root/autodl-tmp/_v9work"
ROOT = "/root/autodl-tmp/corpus-v8"
st = json.load(open(os.path.join(FP, "p1_stats28.json")))
SHARDS = sorted(st)
TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
MULTI = np.load(os.path.join(OUT, "multi.npy"))
UA = {n: np.load(os.path.join(FP, "u_" + n + ".npy"), mmap_mode="r") for n in SHARDS}


def read_span(name, a, b):
    """读分片 name 的第 a..b (不含 b) 个 token。"""
    p = os.path.join(ROOT, name, name + ".bin")
    with open(p, "rb", buffering=0) as f:
        f.seek(a * 2)
        raw = f.read((b - a) * 2)
    return np.frombuffer(raw, dtype=np.uint16)


def dec(ids):
    return TOK.decode(np.asarray(ids, dtype=np.int64).tolist())


lines = []


def say(s):
    print(s, flush=True)
    lines.append(s)


def core_count(h):
    """该哈希出现在几个分片里。"""
    k = 0
    for n in SHARDS:
        u = UA[n]
        p = int(np.searchsorted(u, h))
        if p < u.size and int(u[p]) == int(h):
            k += 1
    return k


def find_occurrences(h):
    """返回 [(shard, docid, rel, abs_pos)] —— 在已保存的 h_/d_/r_ 里找。"""
    out = []
    for n in SHARDS:
        hh = np.load(os.path.join(FP, "h_" + n + ".npy"))
        idx = np.flatnonzero(hh == h)
        if idx.size:
            dd = np.load(os.path.join(FP, "d_" + n + ".npy"))
            rr = np.load(os.path.join(FP, "r_" + n + ".npy"))
            eos = np.load(os.path.join(FP, "eos_" + n + ".npy"))
            for i in idx[:2]:
                d = int(dd[i]); rel = int(rr[i])
                base = int(eos[d - 1]) + 1 if d > 0 else 0
                out.append(dict(shard=n, doc=d, rel=rel, abs=base + rel))
        del hh
    return out


def main():
    t0 = time.time()
    ANCHOR = "za__00000"
    z = np.load(os.path.join(DOC, ANCHOR + ".npz"))
    doclen, tot, cov = z["doclen"], z["tot"], z["cov"]
    eos = np.load(os.path.join(FP, "eos_" + ANCHOR + ".npy"))
    hh = np.load(os.path.join(FP, "h_" + ANCHOR + ".npy"))
    dd = np.load(os.path.join(FP, "d_" + ANCHOR + ".npy"))
    rr = np.load(os.path.join(FP, "r_" + ANCHOR + ".npy"))

    # 覆盖判定
    pos = np.searchsorted(MULTI, hh)
    ok = pos < MULTI.size
    covw = np.zeros(hh.size, bool)
    covw[ok] = MULTI[pos[ok]] == hh[ok]
    del pos, ok

    ratio = np.zeros(doclen.size, float)
    have = tot > 0
    ratio[have] = cov[have] / tot[have]

    picks = []
    order = np.argsort(-cov)
    for d in order[:3]:
        picks.append(("高覆盖 top%d" % (len(picks) + 1), int(d)))
    mid = np.flatnonzero((cov >= 2) & (cov <= 3))
    for d in mid[:2]:
        picks.append(("中等覆盖", int(d)))
    one = np.flatnonzero(cov == 1)
    for d in one[:2]:
        picks.append(("低覆盖 cov=1", int(d)))

    say("=== za__00000 抽样文档（文档号 / token 数 / 抽样窗口 / 被覆盖窗口 / 覆盖率）===")
    for lab, d in picks:
        say("  %-14s doc=%-7d doclen=%-6d tot=%-3d cov=%-3d ratio=%.3f"
            % (lab, d, doclen[d], tot[d], cov[d], ratio[d]))

    # ---- 逐篇展开 ----
    det = []
    for lab, d in picks[:5]:
        a = int(eos[d - 1]) + 1 if d > 0 else 0
        b = int(eos[d])
        seg = read_span(ANCHOR, a, b)
        say("\n--- [%s] %s doc=%d, %d tokens ---" % (lab, ANCHOR, d, seg.size))
        say("原文（前 500 字）：")
        say("  " + dec(seg[:900]).replace("\n", " ⏎ ")[:700])
        idx = np.flatnonzero(dd == d)
        cidx = idx[covw[idx]]
        if cidx.size:
            say("该篇被其他分片覆盖的抽样窗口 %d 个，相对位置(token)/窗口哈希:" % cidx.size)
            for i in cidx[:12]:
                say("    rel=%-7d hash=%d" % (int(rr[i]), int(hh[i])))
        # 被覆盖窗口的上下文（每个窗口前后各 60 token）
        for j, i in enumerate(cidx[:3]):
            p = a + int(rr[i])
            lo = max(a, p - 70)
            hi = min(b, p + 16 + 90)
            say("  片段[%d] 上下文：%s" % (j + 1, dec(read_span(ANCHOR, lo, hi)).replace("\n", " ⏎ ")[:400]))
        det.append(dict(label=lab, doc=d, doclen=int(doclen[d]), tot=int(tot[d]),
                        cov=int(cov[d]), n_cov_win=int(cidx.size)))

    # ---- 选几个重复哈希，跨分片对照 ----
    say("\n=== 跨分片对照：同一个 16-gram 在别的分片里长什么样 ===")
    cand = []
    seen_core = {}
    for i in np.flatnonzero(covw):
        h = int(hh[i])
        if h in seen_core:
            continue
        k = core_count(np.uint64(h))
        seen_core[h] = k
        cand.append((h, k))
        if len(cand) > 400:
            break
    two = [c for c in cand if c[1] == 2]
    many = sorted([c for c in cand if c[1] >= 4], key=lambda x: -x[1])
    chosen = two[:3] + many[:3]
    segrec = []
    for h, k in chosen:
        occ = find_occurrences(np.uint64(h))
        say("\n--- hash=%d, 出现在 %d 个分片, 共找到 %d 处 ---" % (h, k, len(occ)))
        rec = dict(hash=h, n_shards=k, occ=[])
        for o in occ[:6]:
            n = o["shard"]
            eosn = np.load(os.path.join(FP, "eos_" + n + ".npy"))
            d = o["doc"]
            lo = max(0, o["abs"] - 70)
            dlen = (int(eosn[d]) - (int(eosn[d - 1]) + 1)) if d > 0 else int(eosn[d])
            hi = min(int(eosn[d]), o["abs"] + 16 + 90)
            txt = dec(read_span(n, lo, hi)).replace("\n", " ⏎ ")
            say("  [%s doc=%d rel=%d doclen=%d] %s" % (n, d, o["rel"], dlen, txt[:330]))
            rec["occ"].append(dict(shard=n, doc=d, rel=o["rel"], doclen=dlen, text=txt[:330]))
        segrec.append(rec)

    json.dump(dict(docs=det, segments=segrec), open(os.path.join(OUT, "p5_segments.json"), "w"),
              ensure_ascii=False, indent=1)
    open(os.path.join(OUT, "p5_segments.txt"), "w").write("\n".join(lines))
    say("\nDONE %.0fs" % (time.time() - t0))


main()
