"""v9 p8: java_residual -> code_plus 鐨?**1/8 鍙ｅ緞** 瀹炴祴 + 鏂囨。绾ц鐩栨洸绾裤€?
1/8 鎶芥牱鏃?code_plus 鏈?~1.3 浜夸釜鍝堝笇 = 1 GB锛岃涓嶈繘 2 GiB cgroup锛?鎵€浠ユ寜鍝堝笇鏈€楂?4 浣嶏紙16 妗讹級钀界洏锛岄€愭《鍋?uniq / searchsorted銆?
鐢ㄦ硶: v9_p8.py [A 鐨?bin 璺緞] [杈撳嚭 json 鍚峕 [A 鐨?profile 鍚峕
  - code_plus 鐨勬《鏂囦欢鑻ュ凡瀛樺湪鍒欑洿鎺ュ鐢紙B 渚у湪 v9 閲屾病鍙橈級
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

W = "/root/autodl-tmp/_v9work/j8"
os.makedirs(W, exist_ok=True)
OUT = "/root/autodl-tmp/_v9work"
ROOT = "/root/autodl-tmp/corpus-v8"
SMASK = 7          # 1/8
NB = 16
SHIFT = 64 - 4

B = "code_plus"
A_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "java_residual", "java_residual.bin")
OUTJSON = sys.argv[2] if len(sys.argv) > 2 else "p8_java.json"
ANAME = sys.argv[3] if len(sys.argv) > 3 else "java_residual(v8)"


def eos_of(path, chunk_tokens=1 << 22):
    out, off = [], 0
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


def spill(prefix, h, extra=None, extra_prefix=None):
    bk = (h >> np.uint64(SHIFT)).astype(np.int32)
    for b in range(NB):
        sel = np.flatnonzero(bk == b)
        if sel.size:
            with open("%s_%02d.bin" % (prefix, b), "ab") as f:
                f.write(h[sel].tobytes())
            if extra is not None:
                with open("%s_%02d.bin" % (extra_prefix, b), "ab") as f:
                    f.write(extra[sel].tobytes())


def main():
    t0 = time.time()
    haveB = all(os.path.exists(os.path.join(W, "B_%02d.bin" % b)) for b in range(NB))
    if not haveB:
        for b in range(NB):
            fn = os.path.join(W, "B_%02d.bin" % b)
            if os.path.exists(fn):
                os.remove(fn)

        def cbB(h, tot, idx):
            if h.size:
                spill(os.path.join(W, "B"), h)

        nwinB, nkeptB = L.xh64_stream(os.path.join(ROOT, B, B + ".bin"), SMASK, cbB)
        print("B=%s windows=%d sampled=%d  %.0fs" % (B, nwinB, nkeptB, time.time() - t0), flush=True)
    else:
        print("B buckets reused", flush=True)

    for p in ("Ah_", "Ad_"):
        for b in range(NB):
            fn = os.path.join(W, "%s%02d.bin" % (p, b))
            if os.path.exists(fn):
                os.remove(fn)

    eos, nt_A = eos_of(A_PATH)
    ndocs = int(eos.size)
    bounds = np.empty(ndocs + 1, np.int64)
    bounds[0] = -1
    bounds[1:] = eos
    doclen = (np.diff(bounds) - 1).astype(np.int32)
    np.save(os.path.join(OUT, "jr_doclen.npy"), doclen)

    def cbA(h, pos, tot, idx):
        if h.size:
            d = np.searchsorted(eos, pos, side="left").astype(np.int32)
            spill(os.path.join(W, "Ah"), h, d, os.path.join(W, "Ad"))

    nwinA = L.xh64_stream2(A_PATH, SMASK, cbA)
    print("A=%s docs=%d windows=%d  %.0fs" % (ANAME, ndocs, nwinA, time.time() - t0), flush=True)

    tot_cov = np.zeros(ndocs, np.int64)
    tot_all = np.zeros(ndocs, np.int64)
    hit_uniq = uniqA = uniqB = 0
    for b in range(NB):
        fb = os.path.join(W, "B_%02d.bin" % b)
        bh = np.fromfile(fb, dtype=np.uint64) if os.path.exists(fb) else np.empty(0, np.uint64)
        bu = L.uniq(bh)
        del bh
        ah = np.fromfile(os.path.join(W, "Ah_%02d.bin" % b), dtype=np.uint64)
        ad = np.fromfile(os.path.join(W, "Ad_%02d.bin" % b), dtype=np.int32)
        au = L.uniq(ah)
        uniqA += int(au.size)
        uniqB += int(bu.size)
        hh = 0
        if au.size and bu.size:
            pos = np.searchsorted(bu, au)
            ok = pos < bu.size
            hh = int(np.count_nonzero(np.asarray(bu[pos[ok]]) == au[ok]))
        hit_uniq += hh
        covw = np.zeros(ah.size, bool)
        if ah.size and bu.size:
            pos = np.searchsorted(bu, ah)
            ok = pos < bu.size
            covw[ok] = np.asarray(bu[pos[ok]]) == ah[ok]
        if ad.size:
            tot_all += np.bincount(ad, minlength=ndocs).astype(np.int64)
            tot_cov += np.bincount(ad[covw], minlength=ndocs).astype(np.int64)
        print("bucket %02d  A=%9d Au=%9d Bu=%9d  hits=%8d  %.0fs"
              % (b, ah.size, au.size, bu.size, hh, time.time() - t0), flush=True)
        del bu, ah, ad, au, covw

    cont8 = hit_uniq / max(1, uniqA)
    say = lambda s: print(s, flush=True)
    say("\n=== %s -> %s @1/8 : cont = %.4f%%  (uniq %d, hit %d) ==="
        % (ANAME, B, 100 * cont8, uniqA, hit_uniq))
    have = tot_all > 0
    ratio = np.zeros(ndocs, float)
    ratio[have] = tot_cov[have] / tot_all[have]
    w = doclen.astype(np.int64) + 1
    curve = []
    for t in [round(0.05 * i, 2) for i in range(1, 21)]:
        sel = have & (ratio >= t)
        curve.append(dict(t=t, del_docs=int(sel.sum()), del_tok=int(w[sel].sum()),
                          del_tok_pct=100.0 * float(w[sel].sum()) / float(w.sum()),
                          del_cov_pct=100.0 * float(tot_cov[sel].sum()) / max(1, int(tot_cov.sum()))))
        say("  t=%.2f  del_docs=%7d  del_tok=%11d (%6.2f%%)  del_cov=%6.2f%%"
            % (t, curve[-1]["del_docs"], curve[-1]["del_tok"], curve[-1]["del_tok_pct"],
               curve[-1]["del_cov_pct"]))
    hb = np.minimum((ratio * 20).astype(np.int64), 20)
    hh = np.bincount(hb, weights=w, minlength=21)
    say("  鏂囨。瑕嗙洊鍒嗙锛坱oken 鍔犳潈锛夛細")
    for i in range(21):
        lab = "[%.2f,%.2f)" % (i / 20, (i + 1) / 20) if i < 20 else "1.00"
        say("    %-12s %5.2f%%" % (lab, 100.0 * hh[i] / w.sum()))
    json.dump(dict(A=ANAME, B=B, sampled="1/8", smask=SMASK,
                   windows_A=nwinA, docs_A=ndocs, tokens_A=int(nt_A),
                   uniq_A=uniqA, uniq_B=uniqB, hit_uniq=hit_uniq, cont_1of8=cont8,
                   curve=curve, hist_tok=[int(x) for x in hh],
                   seconds=round(time.time() - t0, 1)),
              open(os.path.join(OUT, OUTJSON), "w"), indent=1)
    np.save(os.path.join(OUT, "jr_tot.npy"), tot_all.astype(np.int32))
    np.save(os.path.join(OUT, "jr_cov.npy"), tot_cov.astype(np.int32))
    say("DONE %.0fs" % (time.time() - t0))


main()

