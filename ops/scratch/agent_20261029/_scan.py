import ast, pathlib, sys
root = pathlib.Path(".")
skip = {"tests/test_config_1b.py","tests/test_draft_claims.py"}
files = sorted(list((root/"models").glob("*.py")) + list((root/"tests").glob("*.py")) + [root/"conftest.py", root/"console_utf8.py"])
out=[]
for p in files:
    rel=p.relative_to(root).as_posix()
    if rel in skip: continue
    try: t=ast.parse(p.read_text(encoding="utf-8"))
    except Exception as e: out.append(f"### {rel} PARSE ERR {e}"); continue
    ds=ast.get_docstring(t) or ""
    lines=ds.splitlines()
    out.append(f"### {rel} ({len(lines)}行)")
    out.extend("  "+l for l in lines[:12])
    if len(lines)>12: out.append("  ...")
(root/"__scan.txt").write_text("\n".join(out), encoding="utf-8")
print(len(out))
