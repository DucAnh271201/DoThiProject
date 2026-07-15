import numpy as np
import scipy.sparse as sp
import time

t0=time.time()
d = np.load('data/prepared.npz')
X, timestep, labels, src, dst = d['X'], d['timestep'], d['labels'], d['src'], d['dst']
n = X.shape[0]

# Build symmetric adjacency with self loops
A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(n,n))
A = A + A.T
A.data[:] = 1.0  # binarize
A = A + sp.eye(n)
A = A.tocsr()

deg = np.array(A.sum(1)).flatten()
d_inv_sqrt = np.power(deg, -0.5, where=deg>0)
d_inv_sqrt[deg==0] = 0
D_inv_sqrt = sp.diags(d_inv_sqrt)
A_norm = D_inv_sqrt @ A @ D_inv_sqrt
A_norm = A_norm.tocsr()

# SGC-style propagation (linear approx of 2-layer GCN, Wu et al. 2019)
# standardize features first
mu, sigma = X.mean(0), X.std(0)+1e-6
Xs = (X - mu) / sigma

X1 = A_norm @ Xs
X2 = A_norm @ X1   # 2-hop propagated features -> "GNN module" structural embedding

np.savez('data/gnn_features.npz', X_gnn=X2.astype(np.float32), Xs=Xs.astype(np.float32))
print("GNN (SGC) propagation done in", time.time()-t0, "s")
print("X2 shape:", X2.shape)
