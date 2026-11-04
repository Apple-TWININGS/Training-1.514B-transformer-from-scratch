$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
$script = @'
import os, time, pathlib, sys
import urllib.request

FILE = "math_web/0-10/part-00000-of-00100.parquet"
TOK = pathlib.Path(r"C:\Users\夜神月GSK\.cache\huggingface\token")
tok = TOK.read_text().strip() if TOK.exists() else None

HOSTS = [
    ("hf-mirror", "https://hf-mirror.com/datasets/math-ai/AutoMathText-2.5/resolve/main/" + FILE),
    ("huggingface", "https://huggingface.co/datasets/math-ai/AutoMathText-2.5/resolve/main/" + FILE),
]
out = pathlib.Path(r"D:\_speedtest.bin")
for name, url in HOSTS:
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"} if tok else {})
        t0 = time.time()
        got = 0
        with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                got += len(b)
                if time.time() - t0 > 25:
                    break            #: 只测 25 秒
        el = max(time.time() - t0, 1e-6)
        print(f"{name:12s} {got/1e6:7.1f} MB in {el:5.1f}s = {got/el/1e6:6.2f} MB/s", flush=True)
    except Exception as e:
        print(f"{name:12s} 失败 {type(e).__name__}: {str(e)[:90]}", flush=True)
try:
    out.unlink()
except OSError:
    pass
'@
$p = 'D:\_speedtest.py'
Set-Content -Path $p -Value $script -Encoding UTF8
& $py $p
