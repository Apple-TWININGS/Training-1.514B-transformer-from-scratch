import json, urllib.request
from huggingface_hub import HfApi

api = HfApi()
for repo in ["CASIA-LM/ChineseWebText", "CASIA-LM/ChineseWebText2.0", "m-a-p/MAP-CC", "BAAI/CCI3-Data"]:
    n = 0; tot = 0
    try:
        for it in api.list_repo_tree(repo, repo_type="dataset", recursive=True, expand=True):
            p = getattr(it, "path", None); s = getattr(it, "size", None)
            if p and s and not p.startswith("."):
                n += 1; tot += s
        print(f"{repo}: entries={n} bytes={tot:,} ({tot/1e9:.1f} GB)")
    except Exception as e:
        print(f"{repo}: ERR {type(e).__name__}: {e}")

for q in ["wanng-zh-webtext", "zh-webtext"]:
    try:
        raw = urllib.request.urlopen(
            "https://huggingface.co/api/datasets?search=" + q + "&limit=5", timeout=40).read().decode()
        r = json.loads(raw)
        print("search", q, "->", [(x["id"], x["downloads"]) for x in r] if r else "NO RESULTS")
    except Exception as e:
        print(q, "ERR", e)
