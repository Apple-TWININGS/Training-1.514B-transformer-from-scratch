from huggingface_hub import HfApi
api = HfApi()
# 1) does author Toyhom have the medical dialogue dataset?
for author in ["Toyhom", "thu-coai", "wenge-research"]:
    print("=" * 60)
    print("AUTHOR:", author)
    try:
        ds = list(api.list_datasets(author=author, limit=100))
        for d in ds:
            print("  ", d.id, " dl=", d.downloads)
    except Exception as e:
        print("  ERROR:", type(e).__name__, e)

# 2) try to resolve the specific repo ids that returned 401
print("=" * 60)
for rid in [
    "Toyhom/Chinese-medical-dialogue-data",
    "thu-coai/NaturalConv",
    "lilei1998/Chinese-Chatbot-Corpus",
    "wenge-research/yayi_dialog",
    "zzzzz/definitely-not-real-xyz",
]:
    try:
        i = api.dataset_info(rid)
        print("EXISTS:", rid, i.id)
    except Exception as e:
        print("FAIL:", rid, "->", type(e).__name__, str(e)[:160])
