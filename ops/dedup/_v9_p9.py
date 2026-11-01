"""v9 p9: 构建 corpus-v9 —— 只做减法，只读 v8。

规则
  * 28 个 za/zn 分片：逐文档按「被其他 27 个分片并集覆盖的比例」删（阈值见 spec）
  * java_residual：按 spec（trim 阈值 或 drop）
  * 其余 profile：软链到 v8 原文件（一个字节都不碰）
  * 每篇删除时整篇（含它自己的 EOS）一起搬 => 每篇的 EOS 必然写回

安全
  * 先写 .tmp -> 校验（EOS 个数 == 保留篇数 且 文件大小 == 保留 token 数×2）-> os.replace
  * 全程单进程串行，绝不同时写两个文件
  * corpus-v8 只读

用法: v9_p9.py <spec.json>
"""
import json, os, shutil, sys, time
import numpy as np

OUTROOT = "/root/autodl-tmp/corpus-v9"
SRCROOT = "/root/autodl-tmp/corpus-v8"
WK = "/root/autodl-tmp/_v9work"
FP = os.path.join(WK, "fp")
DOC = os.path.join(WK, "doc")
CH = 1 << 23


def kept_intervals(eos, keep):
    """把「保留的文档」合并成尽量少的连续 token 区间 [(s,e)]，e 为开区间（含该文档的 EOS）。

    注意：合并后一段 run 的结尾要取 run 内最后一篇的 end，即 E[idx[1:]-1]，
    不是 E[idx]（写成 E[idx] 会只保留每个 run 的第一篇 —— 这里踩过一次，
    "EOS 个数 == 保留篇数" 的校验当场把它抓出来了）。
    """
    n = eos.size
    starts = np.empty(n, np.int64)
    starts[0] = 0
    starts[1:] = eos[:-1] + 1
    ends = eos + 1
    s = starts[keep]
    e = ends[keep]
    if s.size == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    brk = np.empty(s.size, bool)
    brk[0] = True
    np.not_equal(s[1:], e[:-1], out=brk[1:])
    idx = np.flatnonzero(brk)
    S = s[idx]
    E = np.empty_like(S)
    E[:-1] = e[idx[1:] - 1]
    E[-1] = e[-1]
    assert int((E - S).sum()) == int((e - s).sum())
    return S, E


def rebuild(name, keep, ndocs_expected):
    src = os.path.join(SRCROOT, name, name + ".bin")
    dst_dir = os.path.join(OUTROOT, name)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, name + ".bin")
    tmp = dst + ".tmp"
    eos = np.load(os.path.join(FP, "eos_" + name + ".npy"))
    assert eos.size == ndocs_expected, (eos.size, ndocs_expected)
    S, E = kept_intervals(eos, keep)
    ntok = 0
    t0 = time.time()
    with open(src, "rb", buffering=0) as f, open(tmp, "wb", buffering=1 << 22) as g:
        for a, b in zip(S.tolist(), E.tolist()):
            f.seek(a * 2)
            g.write(f.read((b - a) * 2))
            ntok += b - a
    # ---- 校验 ----
    sz = os.path.getsize(tmp)
    assert sz == ntok * 2, (sz, ntok)
    neos = 0
    with open(tmp, "rb", buffering=0) as f:
        off = 0
        last = None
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
    assert neos == int(keep.sum()), ("EOS 个数 != 保留篇数", neos, int(keep.sum()))
    assert last == ntok - 1, ("文件结尾不是 EOS", last, ntok)
    os.replace(tmp, dst)
    return dict(mode="rebuild", src=src, dst=dst,
                docs_in=int(eos.size), docs_out=int(keep.sum()),
                tokens_in=int(os.path.getsize(src) // 2),
                tokens_out=int(ntok), eos_out=int(neos), runs=int(S.size),
                secs=round(time.time() - t0, 1))


def main():
    spec = json.load(open(sys.argv[1]))
    os.makedirs(OUTROOT, exist_ok=True)
    man = json.load(open(os.path.join(SRCROOT, "manifest.json")))
    prof = man["profiles"]
    SHARDS = sorted([n for n in prof if n.startswith(("za__", "zn__"))])
    assert len(SHARDS) == 28, len(SHARDS)
    tza = float(spec["za_t"])
    jmode = spec.get("java", {"mode": "keep"})

    build = {}
    # ---------- 28 个 za/zn ----------
    for name in SHARDS:
        z = np.load(os.path.join(DOC, name + ".npz"))
        doclen, tot, cov = z["doclen"], z["tot"], z["cov"]
        have = tot > 0
        ratio = np.zeros(doclen.size, float)
        ratio[have] = cov[have] / tot[have]
        keep = ~(have & (ratio >= tza))
        rec = rebuild(name, keep, doclen.size)
        rec["tokens_in"] = int(prof[name]["train_tokens"])
        rec["threshold"] = tza
        rec["docs_with_coverage"] = int(have.sum())
        build[name] = rec
        print("%-10s docs %7d -> %7d   tok %11d -> %11d  runs=%5d  eos_ok  %.1fs"
              % (name, rec["docs_in"], rec["docs_out"], rec["tokens_in"], rec["tokens_out"],
                 rec["runs"], rec["secs"]), flush=True)
        del z, doclen, tot, cov, ratio, keep

    # ---------- java_residual ----------
    if jmode["mode"] == "drop":
        build["java_residual"] = dict(mode="drop", src=os.path.join(SRCROOT, "java_residual", "java_residual.bin"),
                                      docs_in=int(np.load(os.path.join(WK, "jr_doclen.npy")).size),
                                      tokens_in=int(prof["java_residual"]["train_tokens"]),
                                      tokens_out=0, docs_out=0)
        print("java_residual DROPPED", flush=True)
    elif jmode["mode"] == "trim":
        tj = float(jmode["t"])
        doclen = np.load(os.path.join(WK, "jr_doclen.npy"))
        tot = np.load(os.path.join(WK, "jr_tot.npy"))
        cov = np.load(os.path.join(WK, "jr_cov.npy"))
        have = tot > 0
        ratio = np.zeros(doclen.size, float)
        ratio[have] = cov[have] / tot[have]
        keep = ~(have & (ratio >= tj))
        eosj, nt = None, None
        # 重新扫 java_residual 的 EOS（p8 没落盘）
        out = []
        off = 0
        with open(os.path.join(SRCROOT, "java_residual", "java_residual.bin"), "rb", buffering=0) as f:
            while True:
                raw = f.read(CH * 2)
                if not raw:
                    break
                a = np.frombuffer(raw, dtype=np.uint16)
                q = np.flatnonzero(a == 1).astype(np.int64)
                if q.size:
                    out.append(q + off)
                off += len(a)
        eosj = np.concatenate(out) if out else np.empty(0, np.int64)
        assert eosj.size == doclen.size, (eosj.size, doclen.size)
        np.save(os.path.join(FP, "eos_java_residual.npy"), eosj)
        S, E = kept_intervals(eosj, keep)
        src = os.path.join(SRCROOT, "java_residual", "java_residual.bin")
        dst_dir = os.path.join(OUTROOT, "java_residual")
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, "java_residual.bin")
        tmp = dst + ".tmp"
        ntok = 0
        with open(src, "rb", buffering=0) as f, open(tmp, "wb", buffering=1 << 22) as g:
            for a, b in zip(S.tolist(), E.tolist()):
                f.seek(a * 2)
                g.write(f.read((b - a) * 2))
                ntok += b - a
        assert os.path.getsize(tmp) == ntok * 2
        neos = 0
        with open(tmp, "rb", buffering=0) as f:
            while True:
                raw = f.read(CH * 2)
                if not raw:
                    break
                neos += int(np.count_nonzero(np.frombuffer(raw, dtype=np.uint16) == 1))
        assert neos == int(keep.sum()), ("EOS != kept docs", neos, int(keep.sum()))
        os.replace(tmp, dst)
        build["java_residual"] = dict(mode="rebuild", src=src, dst=dst, threshold=tj,
                                      docs_in=int(doclen.size), docs_out=int(keep.sum()),
                                      tokens_in=int(prof["java_residual"]["train_tokens"]),
                                      tokens_out=int(ntok), eos_out=int(neos), runs=int(S.size))
        print("java_residual docs %d -> %d tok %d -> %d eos_ok"
              % (doclen.size, int(keep.sum()), prof["java_residual"]["train_tokens"], ntok), flush=True)

    # ---------- 其余 profile：软链 ----------
    for name in sorted(prof):
        if name in build:
            continue
        fn = prof[name]["shards"][0]["file"]
        src = os.path.join(SRCROOT, name, fn)
        dst_dir = os.path.join(OUTROOT, name)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, fn)
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst)
        os.symlink(src, dst)
        build[name] = dict(mode="link", src=src, dst=dst, tokens_in=int(prof[name]["train_tokens"]),
                           tokens_out=int(prof[name]["train_tokens"]))
    json.dump(build, open(os.path.join(WK, "v9_build.json"), "w"), indent=1)

    tot_in = sum(b["tokens_in"] for b in build.values())
    tot_out = sum(b["tokens_out"] for b in build.values())
    print("\nprofiles=%d tokens_in=%d tokens_out=%d removed=%d (%.3f%%)"
          % (len(build), tot_in, tot_out, tot_in - tot_out, 100.0 * (tot_in - tot_out) / tot_in),
          flush=True)


main()
