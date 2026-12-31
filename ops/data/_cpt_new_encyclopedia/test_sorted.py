import numpy as np
IDX = "/root/autodl-tmp/corpus-knowledge-cpt/_cwt_build/old_index"
Uf = np.load(IDX + "/union.full.npy", mmap_mode="r")
print(Uf.dtype, Uf.shape, Uf[:2])
x = Uf[12345:12350].copy()
pos = np.searchsorted(Uf, x)
pos2 = np.clip(pos, 0, len(Uf) - 1)
print("hits", (Uf[pos2] == x))
y = np.array([b"\x00" * 16], dtype="V16")
pos = np.searchsorted(Uf, y); print("zero hit", Uf[np.clip(pos,0,len(Uf)-1)] == y)
lead = np.load("/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/old_wiki_lead.npy")
print("lead", lead.dtype, lead.shape, lead[:1])
