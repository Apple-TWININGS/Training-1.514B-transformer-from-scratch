from huggingface_hub import HfApi
api = HfApi()

for repo in ["codeparrot/github-code-clean", "codeparrot/github-code"]:
    print("=" * 70)
    print("REPO:", repo)
    try:
        info = api.dataset_info(repo, files_metadata=True)
    except Exception as e:
        print("ERROR:", type(e).__name__, e)
        continue
    sib = info.siblings or []
    tot = 0
    pq_tot = 0
    pq = []
    for s in sib:
        sz = s.size or 0
        tot += sz
        if s.rfilename.endswith(".parquet"):
            pq.append((s.rfilename, sz))
            pq_tot += sz
    print("FILES:", len(sib), " TOTAL_BYTES:", tot, " GB:", round(tot / 1024**3, 4))
    print("PARQUET_FILES:", len(pq), " PARQUET_BYTES:", pq_tot, " GB:", round(pq_tot / 1024**3, 4))
    if pq:
        mx = max(pq, key=lambda x: x[1])
        print("MAX_SINGLE_PARQUET:", mx[0], mx[1], "bytes =", round(mx[1] / 1024**3, 4), "GB")
        print("FIRST_3:", pq[:3])
        print("LAST_2:", pq[-2:])
    print("license(tags):", [t for t in (info.tags or []) if t.startswith("license:")])
    print("cardData.license:", (info.card_data or {}).get("license"))
    print("gated:", info.gated, " lastModified:", info.lastModified)
