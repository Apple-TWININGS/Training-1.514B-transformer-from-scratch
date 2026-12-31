import json
d = json.load(open("/tmp/dumpstatus.json"))
for name, jobs in d.get("jobs", {}).items():
    files = jobs.get("files", {})
    for fn in files:
        if fn == "zhwiki-20261201-pages-articles.xml.bz2":
            print(name, jobs.get("status"), fn, files[fn].get("size"), files[fn].get("md5"), files[fn].get("sha1"))
print("jobs:", list(d.get("jobs", {}).keys()))
