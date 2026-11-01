import io, json, time, collections, threading
from concurrent.futures import ThreadPoolExecutor
import requests
import pyarrow.parquet as pq

REPO = "opencsg/chinese-fineweb-edu-v2"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/data"

_local = threading.local()
def sess():
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers["User-Agent"] = "dsh-probe/1.0"
        a = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=16, max_retries=3)
        s.mount("https://", a)
        _local.s = s
    return _local.s

class HttpRangeFile(io.RawIOBase):
    """Minimal seekable HTTP file: one range GET per read, no HEAD, no caching."""
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.pos = 0
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self): return True
    def readable(self): return True

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0:
            return b""
        end = min(self.pos + n, self.size) - 1
        r = sess().get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=90)
        r.raise_for_status()
        b = r.content
        self.pos += len(b)
        return b

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)

URLS = {}
def url_and_size(i):
    """Resolve the 302 once and reuse the final CDN URL for all range GETs."""
    if i in URLS:
        return URLS[i]
    u = f"{BASE}/{i:05d}.parquet"
    r = sess().get(u, headers={"Range": "bytes=0-0"}, timeout=90, allow_redirects=True)
    r.raise_for_status()
    cr = r.headers.get("Content-Range", "")
    size = int(cr.split("/")[-1]) if "/" in cr else None
    CDN[i] = r.url          # final signed CDN url, no more redirects
    URLS[i] = (u, size)
    return URLS[i]

CDN = {}
def cdn_url(i):
    if i not in CDN:
        url_and_size(i)
    return CDN[i]

def exact_for_file(i):
    u, size = url_and_size(i)
    f = HttpRangeFile(cdn_url(i), size)
    pf = pq.ParquetFile(f)
    md = pf.metadata
    names = [md.row_group(0).column(j).path_in_schema for j in range(md.row_group(0).num_columns)]
    si = names.index("source")
    c = collections.Counter()
    mixed = []
    for g in range(md.num_row_groups):
        rg = md.row_group(g)
        st = rg.column(si).statistics
        if st.min == st.max:
            c[st.min] += rg.num_rows
        else:
            mixed.append(g)
    for g in mixed:
        t = pf.read_row_group(g, columns=["source"])
        for v, n in collections.Counter(t.column("source").to_pylist()).items():
            c[v] += n
    return i, dict(c), len(mixed), md.num_rows

if __name__ == "__main__":
    for i in [0, 1, 50]:
        t0 = time.time()
        i, c, nm, nr = exact_for_file(i)
        print(f"file {i:05d} rows={nr} mixed={nm} elapsed={time.time()-t0:.1f}s")
        print("   ", json.dumps(c, ensure_ascii=False, sort_keys=True))
