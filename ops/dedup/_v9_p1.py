"""v9 p1: 28 个 za/zn 分片 —— 从 corpus-v8 实测指纹 + 文档结构 + 每窗口文档归属。

输出 /root/autodl-tmp/_v9work/ :
  h_<name>.npy    uint64  抽样窗口哈希，**流序（含重复）**，与 d_<name>.npy 一一对应
  d_<name>.npy    int32   该窗口起点所属文档号
  u_<name>.npy    uint64  sorted unique 哈希（= 该分片的 1/64 内容定址指纹）
  eos_<name>.npy  int64   文档结束符位置
  p1_<name>.json          统计
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

ROOT = "/root/autodl-tmp/corpus-v8"
OUT = "/root/autodl-tmp/_v9work/fp"
SMASK = 63
os.makedirs(OUT, exist_ok=True)

SHARDS = ["za__%05d" % i for i in range(0, 20)] + ["zn__%05d" % i for i in range(200, 208)]
assert len(SHARDS) == 28


def shard_path(n):
    return os.path.join(ROOT, n, n + ".bin")


def eos_of(path, chunk_tokens=1 << 22):
    out = []
    off = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            raw = f.read(chunk_tokens * 2)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.uint16)
            q = np.flatnonzero(a == 1).astype(np.int64)
            if q.size:
                out.append(q + off)
            off += len(a)
    return (np.concatenate(out) if out else np.empty(0, np.int64)), off


def main():
    t_all = time.time()
    stats = {}
    for name in SHARDS:
        t0 = time.time()
        path = shard_path(name)
        eos, ntok = eos_of(path)
        tail = int(ntok - (int(eos[-1]) + 1)) if eos.size else int(ntok)
        parts_h, parts_p = [], []

        def cb(h, pos, tot, idx):
            if h.size:
                parts_h.append(h)
                parts_p.append(pos)

        nwin = L.xh64_stream2(path, SMASK, cb)
        h = np.concatenate(parts_h) if parts_h else np.empty(0, np.uint64)
        pos = np.concatenate(parts_p) if parts_p else np.empty(0, np.int64)
        del parts_h, parts_p
        docid = np.searchsorted(eos, pos, side="left").astype(np.int32)
        prev = np.where(docid > 0, eos[np.maximum(docid - 1, 0)], np.int64(-1))
        rel = (pos - (prev + 1)).astype(np.int32)
        np.save(os.path.join(OUT, "h_" + name + ".npy"), h)
        np.save(os.path.join(OUT, "d_" + name + ".npy"), docid)
        np.save(os.path.join(OUT, "r_" + name + ".npy"), rel)
        np.save(os.path.join(OUT, "eos_" + name + ".npy"), eos)
        u = L.uniq(h)
        np.save(os.path.join(OUT, "u_" + name + ".npy"), u)
        # 文档长度（token，不含 EOS）
        bounds = np.empty(eos.size + 1, np.int64)
        bounds[0] = -1
        bounds[1:] = eos
        doclen = np.diff(bounds) - 1
        rec = dict(profile=name, path=path, tokens=ntok, windows=nwin,
                   sampled=int(h.size), uniq=int(u.size), docs=int(eos.size),
                   doclen_sum=int(doclen.sum()), doclen_max=int(doclen.max()) if doclen.size else 0,
                   tail_after_last_eos=tail, secs=round(time.time() - t0, 1))
        stats[name] = rec
        print("%-10s tok=%11d win=%11d samp=%8d uniq=%8d docs=%7d maxdoc=%6d %.1fs"
              % (name, ntok, nwin, h.size, u.size, eos.size, rec["doclen_max"], rec["secs"]), flush=True)
        del h, pos, docid, rel, prev, u, eos, doclen

    json.dump(stats, open(os.path.join(OUT, "p1_stats28.json"), "w"), indent=1)
    tw = sum(s["tokens"] for s in stats.values())
    print("TOTAL shards=%d tokens=%d windows=%d sampled=%d uniq_sum=%d docs=%d elapsed=%.0fs"
          % (len(stats), tw, sum(s["windows"] for s in stats.values()),
             sum(s["sampled"] for s in stats.values()),
             sum(s["uniq"] for s in stats.values()),
             sum(s["docs"] for s in stats.values()), time.time() - t_all), flush=True)


main()
