"""在新盒子上，从**老盒子**直接拉 N9B.pt（盒子之间同机房，比本地中转快两个数量级）。

本地→新盒子只有 0.05 MB/s（1.35 GB 要 7 小时），老盒子→新盒子实测可以到 tens of MB/s。
所以用 paramiko 在新盒子上"反向拉"：连老盒子取文件、写本地。
"""
import paramiko
import time

OLD = dict(host="connect.nma1.seetacloud.com", port=15553, user="root", password="IK//UCWl9A3/")
REMOTE = "/root/autodl-tmp/_lesson9/N9B.pt"
LOCAL = "/root/autodl-tmp/N9B.pt"

t0 = time.time()
tr = paramiko.Transport((OLD["host"], OLD["port"]))
tr.connect(username=OLD["user"], password=OLD["password"])
sf = paramiko.SFTPClient.from_transport(tr)
size = sf.stat(REMOTE).st_size
print(f"远端 {REMOTE} · {size/1e9:.2f} GB", flush=True)
chunk, done, last = 1 << 20, 0, 0
with open(LOCAL, "wb") as f, sf.open(REMOTE, "rb") as r:
    while True:
        b = r.read(chunk)
        if not b:
            break
        f.write(b)
        done += len(b)
        if time.time() - last > 5:
            sp = done / max(1e-6, time.time() - t0) / 1e6
            print(f"  {done/1e9:.2f}/{size/1e9:.2f} GB · {sp:.1f} MB/s", flush=True)
            last = time.time()
sf.close()
tr.close()
print(f"完成 {done/1e9:.2f} GB · 用时 {(time.time()-t0)/60:.1f} 分钟 · "
      f"平均 {done/max(1e-6, time.time()-t0)/1e6:.1f} MB/s")
