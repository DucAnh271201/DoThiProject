import pandas as pd
import numpy as np
import scipy.sparse as sp
import time

t0=time.time()
DATA='data/elliptic_bitcoin_dataset'

feat = pd.read_csv(f'{DATA}/elliptic_txs_features.csv', header=None)
feat.columns = ['txId','timestep'] + [f'f{i}' for i in range(165)]

classes = pd.read_csv(f'{DATA}/elliptic_txs_classes.csv')
classes['label'] = classes['class'].map({'1':1, '2':0, 'unknown':-1})

edges = pd.read_csv(f'{DATA}/elliptic_txs_edgelist.csv')

# map txId -> node index
tx_ids = feat['txId'].values
id2idx = {tx:i for i,tx in enumerate(tx_ids)}

n = len(tx_ids)
X = feat[[f'f{i}' for i in range(165)] ].values.astype(np.float32)
timestep = feat['timestep'].values.astype(np.int32)

labels = classes.set_index('txId').loc[tx_ids]['label'].values.astype(np.int32)

# edges -> indices
src = edges['txId1'].map(id2idx).values
dst = edges['txId2'].map(id2idx).values
valid = (~pd.isnull(src)) & (~pd.isnull(dst))
src = src[valid]; dst = dst[valid]

print("n nodes:", n, "n edges:", len(src))
print("label counts:", np.unique(labels, return_counts=True))

np.savez('data/prepared.npz',
          X=X, timestep=timestep, labels=labels, src=src, dst=dst)
print("saved in", time.time()-t0, "s")
