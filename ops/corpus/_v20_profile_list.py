import json
from collections import Counter

m = json.load(open("/root/autodl-tmp/corpus-v20/manifest.json"))
rows = sorted(((v["tokens_manifest"], k) for k, v in m["profiles"].items()), reverse=True)
print(f"{'profile':28s}{'B token':>10s}")
for t, k in rows:
    print(f"  {k:26s}{t/1e9:9.3f}")
print(f"\n合计 {sum(t for t,_ in rows)/1e9:.3f} B · {len(rows)} 个 profile")

#: 关键词命中，回答「有没有 X」
GROUPS = {
    "数学": r"math|numina|amt|arxiv",
    "物理/天文": r"phys|astro|camel|cosmo",
    "化学": r"chem",
    "代码": r"code|cpp|java|python|starcoder",
    "英文": r"en_|english|gutenberg|c4",
    "中文网页": r"sky|zh_|news|baidu",
    "小说/文学": r"novel|lit|fiction|ic2_lit|story|wuxia",
    "百科": r"wiki|baike",
    "问答": r"qa|dialog",
    "书籍": r"book",
    "法规": r"law|gov|md_law|md_gov",
    "管理/经管": r"manage|econ|fin|biz|business",
}
print("\n关键词命中（用于回答「这个领域有没有」）：")
for name, pat in GROUPS.items():
    import re
    hit = [(k, t) for t, k in rows if re.search(pat, k, re.I)]
    tot = sum(t for _k, t in hit) / 1e9
    names = ", ".join(k for k, _t in hit[:5])
    print(f"  {name:10s} {tot:6.3f} B · {len(hit)} 个 profile · {names}")
