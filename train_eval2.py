import numpy as np, sys, time, pickle
sys.path.insert(0, '.')
from model2 import NeighborSampler, HybridGNNTransformer
from gnn_explainer import GNNExplainerForHybrid
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

d = np.load('data/prepared.npz')
adj = np.load('data/adjacency_csr.npz')
walks_d = np.load('data/walks.npz')
gnn_feat = np.load('data/gnn_features.npz')  

X, timestep, labels = d['X'], d['timestep'], d['labels']
indptr, indices = adj['indptr'], adj['indices']
walks = walks_d['walks']
Xgnn_sgc = gnn_feat['X_gnn']
Xraw_std = gnn_feat['Xs']

mu, sigma = X.mean(0), X.std(0) + 1e-6
Xs = ((X - mu) / sigma).astype(np.float64)

mask = labels >= 0
nodes_all = np.where(mask)[0]
y_all = labels[nodes_all].astype(np.float64)
ts_all = timestep[nodes_all]

train_mask = ts_all <= 34
test_mask = ts_all > 34
train_nodes, test_nodes = nodes_all[train_mask], nodes_all[test_mask]
y_train, y_test = y_all[train_mask], y_all[test_mask]
print("train n=", len(train_nodes), "test n=", len(test_nodes))

FANOUT = (10, 10)
sampler = NeighborSampler(indptr, indices, fanout=FANOUT, seed=0)


def metrics(y_true, y_prob, thresh=0.5):
    y_pred = (y_prob >= thresh).astype(int)
    return dict(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        auc=roc_auc_score(y_true, y_prob),
    )


results = {}
roc_data = {}

# ---- classic baselines (unchanged, for reference) ----
lr = LogisticRegression(max_iter=300, class_weight='balanced')
lr.fit(Xraw_std[train_nodes], y_train)
p = lr.predict_proba(Xraw_std[test_nodes])[:, 1]
results['Logistic Regression (raw)'] = metrics(y_test, p)
roc_data['Logistic Regression'] = roc_curve(y_test, p)

rf = RandomForestClassifier(n_estimators=100, max_depth=12, class_weight='balanced', n_jobs=-1, random_state=0)
rf.fit(Xraw_std[train_nodes], y_train)
p = rf.predict_proba(Xraw_std[test_nodes])[:, 1]
results['Random Forest (raw)'] = metrics(y_test, p)
roc_data['Random Forest'] = roc_curve(y_test, p)

lr_sgc = LogisticRegression(max_iter=300, class_weight='balanced')
lr_sgc.fit(Xgnn_sgc[train_nodes], y_train)
p = lr_sgc.predict_proba(Xgnn_sgc[test_nodes])[:, 1]
results['GNN-only (SGC+LR, non-learnable)'] = metrics(y_test, p)
roc_data['GNN-only (SGC)'] = roc_curve(y_test, p)

# ---- new learnable joint models (Keys 1,2,3,5) ----
def run(mode, epochs=15, seed=0):
    t0 = time.time()
    m = HybridGNNTransformer(in_dim=165, seed=seed)
    m.mode = mode
    m.fit(Xs, sampler, walks, train_nodes, y_train, epochs=epochs, batch_size=256, lr=2e-3, verbose=False)
    p = m.predict_proba(Xs, sampler, walks, test_nodes)
    print(f"  [{mode}] trained in {time.time()-t0:.1f}s")
    return m, p

m_g, p_g = run('gnn_only')
results['GNN-only (learnable GraphSAGE)'] = metrics(y_test, p_g)
roc_data['GNN-only (learnable)'] = roc_curve(y_test, p_g)

m_t, p_t = run('transformer_only')
results['Transformer-only (walk-sequence)'] = metrics(y_test, p_t)
roc_data['Transformer-only'] = roc_curve(y_test, p_t)

m_h, p_h = run('hybrid')
results['Hybrid GNN-Transformer (joint, v2)'] = metrics(y_test, p_h)
roc_data['Hybrid (joint v2)'] = roc_curve(y_test, p_h)

for k, v in results.items():
    print(k, {kk: round(vv, 4) for kk, vv in v.items()})

with open('results2.pkl', 'wb') as f:
    pickle.dump({'results': results, 'roc_data': roc_data, 'hybrid_model': m_h}, f)
print("DONE")
