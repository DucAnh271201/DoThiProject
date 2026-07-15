"""Bước tiền xử lý bổ sung cho bản v2: xây CSR adjacency (cho neighbor sampling)
và random-walk sequences (cho Transformer branch). Chạy sau prep.py, trước train_eval2.py."""
import numpy as np, time

DATA_PREPARED = 'data/prepared.npz'
OUT_ADJ = 'data/adjacency_csr.npz'
OUT_WALKS = 'data/walks.npz'
WALK_LEN = 8

t0 = time.time()
d = np.load(DATA_PREPARED)
X, timestep, labels, src, dst = d['X'], d['timestep'], d['labels'], d['src'], d['dst']
n = X.shape[0]

# ---- build undirected CSR adjacency ----
edges_all_src = np.concatenate([src, dst])
edges_all_dst = np.concatenate([dst, src])
order = np.argsort(edges_all_src, kind='stable')
es, ed = edges_all_src[order], edges_all_dst[order]
counts = np.bincount(es, minlength=n)
indptr = np.zeros(n + 1, dtype=np.int64)
indptr[1:] = np.cumsum(counts)
indices = ed.astype(np.int32)
np.savez(OUT_ADJ, indptr=indptr, indices=indices)
print("CSR adjacency built in", time.time() - t0, "s; avg degree:", counts.mean())

# ---- build random-walk sequences (per node) for Transformer branch ----
t0 = time.time()
deg = indptr[1:] - indptr[:-1]
rng = np.random.RandomState(42)
walks = np.zeros((n, WALK_LEN), dtype=np.int32)
walks[:, 0] = np.arange(n)
cur = np.arange(n)
for step in range(1, WALK_LEN):
    d_cur = deg[cur]
    safe_deg = np.maximum(d_cur, 1)
    offsets = (rng.random(n) * safe_deg).astype(np.int64)
    offsets = np.minimum(offsets, safe_deg - 1)
    idx = indptr[cur] + offsets
    nxt = np.where(d_cur > 0, indices[idx], cur)
    walks[:, step] = nxt
    cur = nxt
np.savez(OUT_WALKS, walks=walks)
print("random walks built in", time.time() - t0, "s; shape:", walks.shape)
