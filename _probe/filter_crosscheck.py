import json, urllib.request, urllib.parse, time

def g(u, tries=4):
    for a in range(tries):
        try:
            return json.loads(urllib.request.urlopen(u, timeout=240).read().decode("utf-8"))
        except Exception as e:
            last = e
            time.sleep(3 + a * 5)
    raise last

vals = ["CCI3", "IndustryCorpus2", "TeleChat", "ChineseWebText", "wanjuan", "SkyPile", "WuDao", "MiChao"]
print("=== datasets-server /filter num_rows_total on v2 (viewer partial index) ===")
tot = None
for v in vals:
    where = '"source"=\'' + v + '\''
    u = ("https://datasets-server.huggingface.co/filter?dataset=opencsg/chinese-fineweb-edu-v2"
         "&config=default&split=train&where=" + urllib.parse.quote(where) + "&limit=1")
    try:
        r = g(u)
        n = r["num_rows_total"]
        print(f"  {v:<18} {n:>10,}")
    except Exception as e:
        print(f"  {v:<18} ERR {e}")

for v in ["CCI2", "CC100", "wiki", "wiki_zh", "baike", "news", "book", "code", "qa",
          "Industry2", "IndustryCorpus", "wanjuan1.0", "michao", "CHC", "MAP-CC",
          "opencsg-cc", "Skywork", "tele", "OpenCSG", "chinese-fineweb-edu"]:
    where = '"source"=\'' + v + '\''
    u = ("https://datasets-server.huggingface.co/filter?dataset=opencsg/chinese-fineweb-edu-v2"
         "&config=default&split=train&where=" + urllib.parse.quote(where) + "&limit=1")
    try:
        r = g(u, tries=2)
        print(f"  {v:<18} {r['num_rows_total']:>10,}   (absent-value probe)")
    except Exception as e:
        print(f"  {v:<18} ERR {e}")
