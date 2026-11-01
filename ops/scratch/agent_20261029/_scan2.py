import re, pathlib, io, tokenize
root = pathlib.Path(".").resolve()
skip = {"tests/test_config_1b.py","tests/test_draft_claims.py"}
files = sorted(list((root/"models").glob("*.py")) + list((root/"tests").glob("*.py")) + [root/"conftest.py", root/"console_utf8.py"])
pat = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff\-./\\]+\.(?:py|md|json|jsonl|yaml|yml|txt|tex|pt|npz|log|docx|pdf)")
out=[]
for p in files:
    rel=p.relative_to(root).as_posix()
    if rel in skip: continue
    src=p.read_text(encoding="utf-8", errors="replace")
    # collect comment lines + docstrings
    texts=[]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type==tokenize.COMMENT:
                texts.append((tok.start[0], tok.string))
    except Exception: pass
    import ast
    try:
        t=ast.parse(src)
    except Exception: continue
    for node in ast.walk(t):
        if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
            b=getattr(node,"body",None)
            if b and isinstance(b[0],ast.Expr) and isinstance(b[0].value,ast.Constant) and isinstance(b[0].value.value,str):
                for i,line in enumerate(b[0].value.value.splitlines(), start=b[0].lineno):
                    texts.append((i,line))
    seen=set()
    for ln,line in texts:
        for m in pat.finditer(line):
            tok=m.group(0).strip("./\\")
            if tok in seen: continue
            seen.add(tok)
            cand=tok.replace("\\","/")
            if (root/cand).exists(): continue
            if (root/cand.split(":")[0]).exists(): continue
            out.append(f"{rel}:{ln}: {tok}   || {line.strip()[:110]}")
(root/"__paths.txt").write_text("\n".join(out), encoding="utf-8")
print(len(out))
