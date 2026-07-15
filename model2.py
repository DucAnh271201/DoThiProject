import autograd.numpy as anp
import numpy as np
from autograd import grad
import time


class NeighborSampler:
    """GraphSAGE-style fixed-fanout neighbor sampler using a CSR adjacency list.
    Provides real mini-batch graph sampling (Key 5: scalability)."""

    def __init__(self, indptr, indices, fanout=(10, 10), seed=0):
        self.indptr = indptr
        self.indices = indices
        self.deg = indptr[1:] - indptr[:-1]
        self.fanout = fanout
        self.rng = np.random.RandomState(seed)

    def sample(self, nodes, hop):
        """Sample `fanout[hop]` neighbors (with replacement) for each node in `nodes`.
        Returns array of shape (len(nodes), fanout[hop])."""
        f = self.fanout[hop]
        d = self.deg[nodes]
        d_safe = np.maximum(d, 1)
        offsets = (self.rng.random((len(nodes), f)) * d_safe[:, None]).astype(np.int64)
        offsets = np.minimum(offsets, d_safe[:, None] - 1)
        idx = self.indptr[nodes][:, None] + offsets
        neigh = self.indices[idx]
        return neigh  # (B, f)


class HybridGNNTransformer:
    """Joint GCN (mini-batch neighbor sampling, learnable) + Transformer (walk-sequence
    self-attention) fusion model, trained end-to-end via autograd backprop.

    Key 2: GCN weights are learned via backprop (not a fixed precomputed propagation).
    Key 3: Both branches optimized jointly under a single loss (true fusion).
    Key 1: Transformer receives a *sequence of real neighboring transactions*
           (random-walk over the transaction graph), not a reshaped static vector.
    Key 5: Mini-batch neighbor sampling (GraphSAGE-style) instead of full-graph ops.
    """

    def __init__(self, in_dim=165, gcn_hidden=32, gcn_out=24,
                 d_model=24, walk_len=8, seed=0):
        rng = np.random.RandomState(seed)

        def init(*shape, scale=0.1):
            return (rng.randn(*shape) * scale).astype(np.float64)

        self.in_dim = in_dim
        self.walk_len = walk_len
        self.d_model = d_model

        self.params = {
            # --- GCN branch (2-layer GraphSAGE-mean) ---
            'gcn_W1_self': init(in_dim, gcn_hidden),
            'gcn_W1_neigh': init(in_dim, gcn_hidden),
            'gcn_b1': init(gcn_hidden),
            'gcn_W2_self': init(gcn_hidden, gcn_out),
            'gcn_W2_neigh': init(gcn_hidden, gcn_out),
            'gcn_b2': init(gcn_out),

            # --- Transformer branch (self-attention over walk sequence) ---
            'We': init(in_dim, d_model), 'be': init(d_model),
            'Wq': init(d_model, d_model), 'Wk': init(d_model, d_model), 'Wv': init(d_model, d_model),
            'Wo': init(d_model, d_model), 'bo': init(d_model),
            'W1t': init(d_model, d_model), 'b1t': init(d_model),
            'W2t': init(d_model, d_model), 'b2t': init(d_model),
            'pos_emb': init(walk_len, d_model),  # learnable positional embedding

            # --- Fusion classifier ---
            'Wc1': init(gcn_out + d_model, 32), 'bc1': init(32),
            'Wc2': init(32, 1), 'bc2': init(1),
        }
        self.mode = 'hybrid'  # 'hybrid' | 'gnn_only' | 'transformer_only'

    # ---------------- GCN branch ----------------
    def _gcn_forward(self, p, X_self, X_h1, X_h2):
        """X_self: (B, in_dim); X_h1: (B, f1, in_dim) 1-hop neigh of target;
        X_h2: (B, f1, f2, in_dim) 2-hop neigh of each 1-hop neighbor."""
        # layer 1 applied to hop-2 nodes to get their "hidden" repr, then mean-aggregated into hop-1
        h1_neigh_agg = anp.mean(X_h2, axis=2)  # (B, f1, in_dim) - mean of hop2 feats per hop1 node
        h1_self_layer1 = anp.dot(X_h1, p['gcn_W1_self']) + anp.dot(h1_neigh_agg, p['gcn_W1_neigh']) + p['gcn_b1']
        h1 = anp.maximum(0, h1_self_layer1)  # (B, f1, gcn_hidden)

        h1_agg = anp.mean(h1, axis=1)  # (B, gcn_hidden) mean over sampled 1-hop neighbors

        self_layer1 = anp.maximum(0, anp.dot(X_self, p['gcn_W1_self']) +
                                   anp.dot(anp.mean(X_h1, axis=1), p['gcn_W1_neigh']) + p['gcn_b1'])

        h2 = anp.maximum(0, anp.dot(self_layer1, p['gcn_W2_self']) + anp.dot(h1_agg, p['gcn_W2_neigh']) + p['gcn_b2'])
        return h2  # (B, gcn_out)

    # ---------------- Transformer branch ----------------
    def _transformer_forward(self, p, Xwalk):
        """Xwalk: (B, T, in_dim) sequence of real transaction feature vectors from a
        random walk over the transaction graph (T = walk_len)."""
        E = anp.dot(Xwalk, p['We']) + p['be'] + p['pos_emb'][None, :, :]
        Q = anp.tensordot(E, p['Wq'], axes=[[2], [0]])
        K = anp.tensordot(E, p['Wk'], axes=[[2], [0]])
        V = anp.tensordot(E, p['Wv'], axes=[[2], [0]])
        scores = anp.einsum('btd,bsd->bts', Q, K) / anp.sqrt(self.d_model)
        scores = scores - anp.max(scores, axis=2, keepdims=True)
        w = anp.exp(scores)
        w = w / anp.sum(w, axis=2, keepdims=True)
        attn = anp.einsum('bts,bsd->btd', w, V)
        H = E + anp.tensordot(attn, p['Wo'], axes=[[2], [0]]) + p['bo']
        F = anp.maximum(0, anp.tensordot(H, p['W1t'], axes=[[2], [0]]) + p['b1t'])
        F = anp.tensordot(F, p['W2t'], axes=[[2], [0]]) + p['b2t']
        H2 = H + F
        pooled = anp.mean(H2, axis=1)
        return pooled, w

    def forward(self, params, X_self, X_h1, X_h2, Xwalk):
        p = params
        gcn_emb = self._gcn_forward(p, X_self, X_h1, X_h2)
        trans_emb, attn_w = self._transformer_forward(p, Xwalk)

        if self.mode == 'gnn_only':
            combined = anp.concatenate([gcn_emb, anp.zeros_like(trans_emb)], axis=1)
        elif self.mode == 'transformer_only':
            combined = anp.concatenate([anp.zeros_like(gcn_emb), trans_emb], axis=1)
        else:
            combined = anp.concatenate([gcn_emb, trans_emb], axis=1)

        c = anp.maximum(0, anp.dot(combined, p['Wc1']) + p['bc1'])
        logit = anp.dot(c, p['Wc2']) + p['bc2']
        return logit[:, 0], attn_w, gcn_emb, trans_emb

    def loss(self, params, X_self, X_h1, X_h2, Xwalk, y, pos_weight):
        logit, _, _, _ = self.forward(params, X_self, X_h1, X_h2, Xwalk)
        logp = -anp.logaddexp(0, -logit)
        log1mp = -anp.logaddexp(0, logit)
        l = -(pos_weight * y * logp + (1 - y) * log1mp)
        l2 = sum(anp.sum(v ** 2) for k, v in params.items())
        return anp.mean(l) + 1e-5 * l2

    def fit(self, X, sampler, walks, nodes, y, epochs=10, batch_size=256, lr=2e-3, seed=0, verbose=True):
        n = len(nodes)
        pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
        gradfun = grad(self.loss)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(vv) for k, vv in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = 0
        rng = np.random.RandomState(seed)
        for ep in range(epochs):
            perm = rng.permutation(n)
            tot_loss = 0
            nb = 0
            for start in range(0, n, batch_size):
                bidx = perm[start:start + batch_size]
                batch_nodes = nodes[bidx]
                X_self, X_h1, X_h2 = self._build_gcn_batch(X, sampler, batch_nodes)
                Xwalk = X[walks[batch_nodes]]
                yb = y[bidx]

                gparams = gradfun(self.params, X_self, X_h1, X_h2, Xwalk, yb, pos_weight)
                t += 1
                for k in self.params:
                    m[k] = beta1 * m[k] + (1 - beta1) * gparams[k]
                    v[k] = beta2 * v[k] + (1 - beta2) * (gparams[k] ** 2)
                    mhat = m[k] / (1 - beta1 ** t)
                    vhat = v[k] / (1 - beta2 ** t)
                    self.params[k] = self.params[k] - lr * mhat / (np.sqrt(vhat) + eps)
                tot_loss += self.loss(self.params, X_self, X_h1, X_h2, Xwalk, yb, pos_weight)
                nb += 1
            if verbose:
                print(f"  epoch {ep + 1}/{epochs} loss={tot_loss / nb:.4f}")
        return self

    def _build_gcn_batch(self, X, sampler, batch_nodes):
        h1 = sampler.sample(batch_nodes, hop=0)  # (B, f1)
        B, f1 = h1.shape
        h2 = sampler.sample(h1.reshape(-1), hop=1).reshape(B, f1, -1)  # (B, f1, f2)
        X_self = X[batch_nodes]
        X_h1 = X[h1]
        X_h2 = X[h2]
        return X_self, X_h1, X_h2

    def predict_proba(self, X, sampler, walks, nodes, batch_size=1024):
        outs = []
        for start in range(0, len(nodes), batch_size):
            batch_nodes = nodes[start:start + batch_size]
            X_self, X_h1, X_h2 = self._build_gcn_batch(X, sampler, batch_nodes)
            Xwalk = X[walks[batch_nodes]]
            logit, _, _, _ = self.forward(self.params, X_self, X_h1, X_h2, Xwalk)
            outs.append(1 / (1 + np.exp(-np.array(logit))))
        return np.concatenate(outs)