import json, subprocess, sys

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        return "ERR " + str(e)

print("py:", sys.version.split()[0])
for m in ["tokenizers", "orjson", "numpy"]:
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", e.__class__.__name__)

print("tokenizer exists:", sh("ls -l /root/autodl-tmp/tokenizer65k/tokenizer.json"))
print("outdir:", sh("ls -d /root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2"))

out = sh("curl -s --max-time 60 'https://hf-mirror.com/api/datasets/codeparrot/codeparrot-clean'")
try:
    d = json.loads(out)
    fs = [s["rfilename"] for s in d.get("siblings", [])]
    print("nfiles:", len(fs))
    print("first:", fs[:3])
    print("last:", fs[-3:])
except Exception as e:
    print("MIRROR FAIL", e, out[:300])

print("dl dir:", sh("ls -l /root/autodl-tmp/_dl/codeparrot 2>/dev/null | head"))
