# -*- coding: utf-8 -*-
import json
m = json.load(open("ops/data/_cpt_new_encyclopedia/remote_result/manifest.json", encoding="utf-8"))
for k, p in m["profiles"].items():
    print("==", k, "docs", p["docs"], "train_tokens", p["train_tokens"], "content", p["content_tokens"], "bytes", p["bytes"])
    for s in p["shards"]:
        print("   ", s)
print("totals", m["total_train_tokens"], m["total_content_tokens"], m["total_docs"])
print("wiki final", m["profiles"]["zhwiki"]["final"])
print("wiki dedup counters", m["profiles"]["zhwiki"]["dedup"]["counters"])
print("wiki dedup tokens", m["profiles"]["zhwiki"]["dedup"]["drop_reason_tokens"])
print("edu final lens", {k: v for k, v in m["profiles"]["zh_edu"]["final"].items() if k != "shards"})
print("edu source sizes", m["profiles"]["zh_edu"]["source"]["sizes_bytes"])
print("wiki sha", m["profiles"]["zhwiki"]["sha256"])
print("edu sha", m["profiles"]["zh_edu"]["sha256"])
print("verify", {k: (v["ok"], len(v["files"])) for k, v in m["profiles"].items()})
print("qa wiki issues", m["profiles"]["zhwiki"]["qa"]["issues"])
print("qa edu issues", m["profiles"]["zh_edu"]["qa"]["issues"])
