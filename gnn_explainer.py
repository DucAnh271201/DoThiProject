"""
GNNExplainer (Ying et al., 2019) implemented for our custom mini-batch GCN branch.

Given a trained HybridGNNTransformer and a single target node, this learns a soft
edge mask over the node's sampled 1-hop / 2-hop neighborhood and a soft feature
mask, by gradient ascent on the predicted class log-probability, regularized for
sparsity - exactly the GNNExplainer objective, not a heuristic distance ranking.
Model weights are frozen; only the masks are optimized.
"""
import autograd.numpy as anp
import numpy as np
from autograd import grad


def sigmoid(x):
    return 1 / (1 + anp.exp(-x))


class GNNExplainerForHybrid:
    def __init__(self, model, X, sampler, walks):
        self.model = model
        self.X = X
        self.sampler = sampler
        self.walks = walks

    def _masked_forward(self, mask_params, p, X_self, X_h1, X_h2, Xwalk):
        edge_mask_h1 = sigmoid(mask_params['edge_h1'])       # (f1,)
        edge_mask_h2 = sigmoid(mask_params['edge_h2'])       # (f1, f2)
        feat_mask = sigmoid(mask_params['feat'])             # (in_dim,)

        X_self_m = X_self * feat_mask
        X_h1_m = X_h1 * feat_mask
        X_h2_m = X_h2 * feat_mask

        # ---- GCN branch with masked aggregation ----
        w_h2 = edge_mask_h2[None, :, :, None]
        h1_neigh_agg = anp.sum(X_h2_m[None] * w_h2, axis=2) / (anp.sum(edge_mask_h2) + 1e-6) * edge_mask_h2.shape[1]
        h1_neigh_agg = h1_neigh_agg[0]
        h1_pre = anp.dot(X_h1_m, p['gcn_W1_self']) + anp.dot(h1_neigh_agg, p['gcn_W1_neigh']) + p['gcn_b1']
        h1 = anp.maximum(0, h1_pre)  # (1, f1, hidden)

        w_h1 = edge_mask_h1[None, :, None]
        h1_agg = anp.sum(h1 * w_h1, axis=1) / (anp.sum(edge_mask_h1) + 1e-6) * edge_mask_h1.shape[0]

        self_neigh_mean = anp.sum(X_h1_m * w_h1, axis=1) / (anp.sum(edge_mask_h1) + 1e-6) * edge_mask_h1.shape[0]
        self_layer1 = anp.maximum(0, anp.dot(X_self_m, p['gcn_W1_self']) +
                                   anp.dot(self_neigh_mean, p['gcn_W1_neigh']) + p['gcn_b1'])
        gcn_emb = anp.maximum(0, anp.dot(self_layer1, p['gcn_W2_self']) + anp.dot(h1_agg, p['gcn_W2_neigh']) + p['gcn_b2'])

        # ---- Transformer branch (feature-masked walk, edges over walk not masked here) ----
        Xwalk_m = Xwalk * feat_mask
        trans_emb, _ = self.model._transformer_forward(p, Xwalk_m)

        combined = anp.concatenate([gcn_emb, trans_emb], axis=1)
        c = anp.maximum(0, anp.dot(combined, p['Wc1']) + p['bc1'])
        logit = anp.dot(c, p['Wc2']) + p['bc2']
        return logit[:, 0]

    def _loss(self, mask_params, p, X_self, X_h1, X_h2, Xwalk, target_sign, lam_edge=0.01, lam_feat=0.01, lam_ent=0.01):
        logit = self._masked_forward(mask_params, p, X_self, X_h1, X_h2, Xwalk)
        # maximize log P(predicted class) == minimize -target_sign*logit (softplus form)
        pred_logprob = -anp.logaddexp(0, -target_sign * logit)
        edge_h1 = sigmoid(mask_params['edge_h1'])
        edge_h2 = sigmoid(mask_params['edge_h2'])
        feat = sigmoid(mask_params['feat'])

        def entropy(x):
            xe = anp.clip(x, 1e-6, 1 - 1e-6)
            return -anp.mean(xe * anp.log(xe) + (1 - xe) * anp.log(1 - xe))

        sparsity = lam_edge * (anp.mean(edge_h1) + anp.mean(edge_h2)) + lam_feat * anp.mean(feat)
        ent = lam_ent * (entropy(edge_h1) + entropy(edge_h2) + entropy(feat))
        return -anp.mean(pred_logprob) + sparsity + ent

    def explain(self, target_node, fanout, iters=150, lr=0.1, seed=0):
        model, X = self.model, self.X
        batch_nodes = np.array([target_node])
        h1_idx = self.sampler.sample(batch_nodes, hop=0)          # (1, f1)
        B, f1n = h1_idx.shape
        h2_idx = self.sampler.sample(h1_idx.reshape(-1), hop=1).reshape(B, f1n, -1)  # (1, f1, f2)
        X_self = X[batch_nodes]
        X_h1 = X[h1_idx]
        X_h2 = X[h2_idx]
        Xwalk = X[self.walks[batch_nodes]]

        # predicted class of the frozen model determines optimization target
        prob = model.predict_proba(X, self.sampler, self.walks, np.array([target_node]))[0]
        target_sign = 1.0 if prob >= 0.5 else -1.0

        rng = np.random.RandomState(seed)
        f1, f2 = fanout
        mask_params = {
            'edge_h1': (rng.randn(f1) * 0.1).astype(np.float64),
            'edge_h2': (rng.randn(f1, f2) * 0.1).astype(np.float64),
            'feat': (rng.randn(X.shape[1]) * 0.1).astype(np.float64),
        }
        gradfun = grad(self._loss)
        m = {k: np.zeros_like(v) for k, v in mask_params.items()}
        vv = {k: np.zeros_like(v) for k, v in mask_params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for t in range(1, iters + 1):
            g = gradfun(mask_params, model.params, X_self, X_h1, X_h2, Xwalk, target_sign)
            for k in mask_params:
                m[k] = beta1 * m[k] + (1 - beta1) * g[k]
                vv[k] = beta2 * vv[k] + (1 - beta2) * (g[k] ** 2)
                mhat = m[k] / (1 - beta1 ** t)
                vhat = vv[k] / (1 - beta2 ** t)
                mask_params[k] = mask_params[k] - lr * mhat / (np.sqrt(vhat) + eps)

        edge_h1 = 1 / (1 + np.exp(-mask_params['edge_h1']))
        edge_h2 = 1 / (1 + np.exp(-mask_params['edge_h2']))
        feat = 1 / (1 + np.exp(-mask_params['feat']))
        return {
            'edge_importance_hop1': edge_h1,
            'edge_importance_hop2': edge_h2,
            'feature_importance': feat,
            'hop1_neighbor_ids': h1_idx[0],
            'hop2_neighbor_ids': h2_idx[0],
            'predicted_prob': prob,
        }
