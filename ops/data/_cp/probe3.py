import sys
print("py", sys.version.split()[0], sys.executable)
for m in ["tokenizers", "orjson", "numpy", "zstandard", "ijson"]:
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING")
