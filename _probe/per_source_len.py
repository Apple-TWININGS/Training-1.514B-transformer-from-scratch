import json, urllib.request, urllib.parse, time

def g(u, tries=4):
    for a in range(tries):
        try:
            return json.loads(urllib.request.urlopen(u, timeout=240).read().decode("utf-8"))
        except Exception as e:
            last = e
            time.sleep(2 + a * 4)
    raise last

vals = ["CCI3", "IndustryCorpus2", "TeleChat", "ChineseWebText", "wanjuan", "SkyPile", "WuDao", "MiChao"]
print("per-source mean text length from datasets-server /filter (viewer index, 100 rows each)")
print(f"{'source':<18}{'n':>5}{'mean_chars':>12}{'median':>9}{'rows':>13}{'row_share':>11}")
G = 187668844
rows_total = {"IndustryCorpus2": 47703079, "CCI3": 34993984, "TeleChat": 28390543,
              "ChineseWebText": 22845052, "wanjuan": 21607483, "SkyPile": 19390950,
              "WuDao": 8747754, "MiChao": 3989999}
res = {}
for v in vals:
    where = '"source"=\'' + v + '\''
    u = ("https://datasets-server.huggingface.co/filter?dataset=opencsg/chinese-fineweb-edu-v2"
         "&config=default&split=train&where=" + urllib.parse.quote(where) + "&limit=100")
    try:
        r = g(u)
        L = [len(x["row"]["text"]) for x in r["rows"]]
        L.sort()
        mean = sum(L) / len(L)
        res[v] = mean
        print(f"{v:<18}{len(L):>5}{mean:>12.1f}{L[len(L)//2]:>9}{rows_total[v]:>13,}{rows_total[v]/G*100:>10.4f}%")
    except Exception as e:
        print(f"{v:<18} ERR {e}")

if len(res) == 8:
    tot_chars = sum(rows_total[v] * res[v] for v in res)
    print("\nrelative token share estimate (sum of rows x mean_chars, assuming chars~tokens for zh):")
    for v in sorted(res, key=lambda x: -rows_total[x] * res[x]):
        share = rows_total[v] * res[v] / tot_chars * 100
        print(f"  {v:<18} row_share={rows_total[v]/G*100:6.3f}%  char_share~{share:6.3f}%")
