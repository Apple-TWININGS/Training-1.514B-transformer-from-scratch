import json

b = json.load(open(r"D:\my_projects\_dsh_gpu\_v9_build.json"))
za = [n for n in b if n.startswith(("za__", "zn__"))]
print("profiles", len(b))
print("za/zn  n=%d  tokens_in=%d  tokens_out=%d  removed=%d  docs_in=%d docs_out=%d" % (
    len(za), sum(b[n]["tokens_in"] for n in za), sum(b[n]["tokens_out"] for n in za),
    sum(b[n]["tokens_in"] - b[n]["tokens_out"] for n in za),
    sum(b[n]["docs_in"] for n in za), sum(b[n]["docs_out"] for n in za)))
j = b["java_residual"]
print("java  tokens_in=%d out=%d removed=%d docs_in=%d out=%d t=%s" % (
    j["tokens_in"], j["tokens_out"], j["tokens_in"] - j["tokens_out"], j["docs_in"], j["docs_out"], j.get("threshold")))
tin = sum(v["tokens_in"] for v in b.values())
tout = sum(v["tokens_out"] for v in b.values())
print("total in=%d out=%d removed=%d (%.4f%%)" % (tin, tout, tin - tout, 100.0 * (tin - tout) / tin))
print("link=%d rebuild=%d" % (sum(1 for v in b.values() if v["mode"] == "link"),
                             sum(1 for v in b.values() if v["mode"] == "rebuild")))
# za ratio
zt = sum(b[n]["tokens_in"] for n in za)
print("za removed pct of za = %.3f%% ; pct of corpus = %.3f%%" % (
    100.0 * sum(b[n]["tokens_in"] - b[n]["tokens_out"] for n in za) / zt,
    100.0 * sum(b[n]["tokens_in"] - b[n]["tokens_out"] for n in za) / tin))
