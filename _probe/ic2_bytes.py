import json, time, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor

NAMES = ['accommodation_catering_hotel','aerospace','agriculture_forestry_animal_husbandry_fishery',
'artificial_intelligence_machine_learning','automobile','biomedicine','computer_communication',
'computer_programming_code','current_affairs_government_administration','electric_power_energy',
'film_entertainment','finance_economics','fire_safety_food_safety','game','law_judiciary',
'literature_emotion','mathematics_statistics','medicine_health_psychology_traditional_chinese_medicine',
'mining','news_media','other_information_services_information_security','other_manufacturing',
'petrochemical','real_estate_construction','sports','subject_education_education',
'technology_scientific_research','tourism_geography','transportation','water_resources_ocean']

def get(url):
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(2)
    return None

def one(n):
    repo = f"BAAI/IndustryCorpus2_{n}"
    out = {"name": n, "repo": repo, "bytes": 0, "files": 0, "dirs": set(), "langs": set(), "tiers": set()}
    page = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true&expand=true"
    items = get(page)
    if items is None:
        out["error"] = "api failed"
        return out
    for it in items:
        if it.get("type") != "file":
            continue
        p = it["path"]
        if not p.endswith(".parquet"):
            continue
        out["files"] += 1
        out["bytes"] += it.get("size") or 0
        parts = p.split("/")
        if len(parts) >= 3:
            out["dirs"].add(parts[0]); out["langs"].add(parts[1]); out["tiers"].add(parts[2])
    out["dirs"] = sorted(out["dirs"]); out["langs"] = sorted(out["langs"]); out["tiers"] = sorted(out["tiers"])
    return out

res = []
with ThreadPoolExecutor(max_workers=8) as ex:
    for r in ex.map(one, NAMES):
        res.append(r)
        print(f"{r['name']:<58} files={r['files']:<5} bytes={r['bytes']:,} langs={r.get('langs')} tiers={r.get('tiers')}", flush=True)

tot_b = sum(r["bytes"] for r in res)
tot_f = sum(r["files"] for r in res)
print(f"\nTOTAL 30 subrepos: bytes={tot_b:,} ({tot_b/1e12:.3f} TB) files={tot_f}")
with open(r"D:\my_projects\Training-a-transformer-from-scratch\_probe\ic2_subrepo_bytes.json", "w", encoding="utf-8") as fh:
    json.dump({"repos": res, "total_bytes": tot_b, "total_files": tot_f}, fh, ensure_ascii=False, indent=1)
print("ok")
