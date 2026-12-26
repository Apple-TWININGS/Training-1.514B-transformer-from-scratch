import yaml

d = yaml.safe_load(open("<HOME>/repo/config-1_5b.yaml", encoding="utf-8"))
print("002 quota    =", d["meta"]["quota"])
print("002 params   =", d["meta"]["params"])
print("002 decay math      =", d["train"]["mix"]["decay"]["math"])
print("002 decay instr_seed=", d["train"]["mix"]["decay"]["instr_seed"])
print("002 note     =", d["meta"]["note"][:60], "...")
