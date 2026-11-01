"""从训练机（老盒子 A）拉 65k 分词器与语料 manifest 到当前 2 卡机 —— 盒子之间直连比公网快。

为什么必须要它：新语料要用**和 500M 完全相同的 65k 分词器**切分，
否则新补的 10B token 和老 14.77B 就不是同一个词表，拼不到一起。
"""
import paramiko

SRC = dict(host="connect.nma1.seetacloud.com", port=41577, user="root", password="Y1rJaanWr/k+")
FILES = [
    ("/root/autodl-tmp/tokenizer65k/tokenizer.json", "/root/autodl-tmp/tok65k/tokenizer.json"),
    ("/root/autodl-tmp/corpus-65k/manifest.json", "/root/autodl-tmp/_corpus_manifest_ref.json"),
]

tr = paramiko.Transport((SRC["host"], SRC["port"]))
tr.connect(username=SRC["user"], password=SRC["password"])
sf = paramiko.SFTPClient.from_transport(tr)
for remote, local in FILES:
    size = sf.stat(remote).st_size
    with sf.open(remote, "rb") as r, open(local, "wb") as w:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            w.write(b)
    print(f"✓ {remote} → {local}  ({size/1e6:.2f} MB)")
sf.close()
tr.close()
print("完成")
