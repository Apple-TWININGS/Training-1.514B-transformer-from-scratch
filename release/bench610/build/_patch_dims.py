from pathlib import Path
p=Path(r"C:\my_projects\Training-a-transformer-from-scratch\release\bench610\judge.py")
s=p.read_text(encoding="utf-8")
s=s.replace('DIMS = ("knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",\n        "fmt", "agent", "domain", "english", "translation")','DIMS = ("knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",\n        "fmt", "agent", "domain", "english", "translation", "longctx")')
p.write_text(s,encoding="utf-8")
p=Path(r"C:\my_projects\Training-a-transformer-from-scratch\release\bench610\build\merge_all.py")
s=p.read_text(encoding="utf-8").replace('DIMS = ["reasoning", "halluc", "eq", "english", "translation", "fmt"]','DIMS = ["reasoning", "halluc", "eq", "english", "translation", "fmt", "longctx"]')
p.write_text(s,encoding="utf-8")
print("dims patched")
