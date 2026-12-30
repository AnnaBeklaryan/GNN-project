"""Graph neural networks (GCN, Kipf & Welling 2017; GraphSAGE, Hamilton et al. 2017).

The encoder turns every actor into a vector using the graph; the decoder scores a pair.
In every epoch we hide a new random set of links, pass messages on the graph that remains and
learn to separate hidden links from non-links; the positive target edges are absent
from the message-passing graph for that training step.
"""
import copy
import torch, torch.nn as nn, torch.nn.functional as Fn
from common import *


def norm_adj(edges, n, kind):
    A = adjacency(edges, n)
    d = np.asarray(A.sum(1)).ravel()
    if kind == "gcn":
        A = A + sp.eye(n); D = sp.diags((d + 1) ** -0.5); M = D @ A @ D
    else:
        M = sp.diags(1 / np.maximum(d, 1)) @ A
    M = M.tocsr()
    T = torch.sparse_csr_tensor(torch.tensor(M.indptr, dtype=torch.int64),
                                torch.tensor(M.indices, dtype=torch.int64),
                                torch.tensor(M.data, dtype=torch.float32), M.shape)
    return T, torch.tensor(np.log1p(d), dtype=torch.float32)[:, None]


class GNN(nn.Module):
    def __init__(self, X, kind="sage", dim=64, dropout=0.5, use_text=True):
        super().__init__()
        self.kind, self.dropout, self.use_text = kind, dropout, use_text
        n = len(X)
        self.register_buffer("X", torch.tensor(X))
        self.text = nn.Linear(X.shape[1], dim)
        self.deg = nn.Linear(1, dim)
        k = 1 if kind == "gcn" else 2
        self.l1, self.l2 = nn.Linear(k * dim, dim), nn.Linear(k * dim, dim)
        self.dec = nn.Sequential(nn.Linear(3 * dim + 3, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def step(self, layer, M, h):
        m = torch.sparse.mm(M, h)
        return layer(m if self.kind == "gcn" else torch.cat([h, m], 1))

    def forward(self, M, logd, pairs):
        drop = lambda a: Fn.dropout(a, self.dropout, self.training)
        h = self.deg(logd)
        if self.use_text:
            h = h + self.text(drop(self.X))
        h1 = drop(Fn.relu(self.step(self.l1, M, h)))
        h2 = self.step(self.l2, M, h1) + h1
        a, b = h2[pairs[:, 0]], h2[pairs[:, 1]]
        da, db = logd[pairs[:, 0]], logd[pairs[:, 1]]
        same = (pairs[:, 0] == pairs[:, 1]).float()[:, None]
        return self.dec(torch.cat([a * b, (a - b).abs(), a + b, da + db, da * db, same], 1)).squeeze(1)


def fit_predict(X, pos, neg, eval_pairs, seed=0, kind="sage", dim=64, dropout=0.5, lr=5e-3,
                wd=1e-4, use_text=True, epochs=300, patience=8, k=330):
    """Train with early stopping on an inner validation set; return P(link) for eval_pairs."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); n = len(X)
    kept, vpos = hide_edges(pos, n, 200, rng)                 # inner validation links
    p = rng.permutation(len(neg)); vneg, tneg = neg[p[:200]], neg[p[200:]]
    vp = torch.tensor(np.vstack([vpos, vneg])); vy = torch.cat([torch.ones(200), torch.zeros(200)])
    Mv = norm_adj(kept, n, kind)
    net = GNN(X, kind, dim, dropout, use_text)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    best, state, bad = 9e9, None, 0
    for ep in range(epochs):
        g, h = hide_edges(kept, n, k, rng)
        q = np.vstack([h, tneg[rng.choice(len(tneg), len(h), replace=False)]])
        y = torch.cat([torch.ones(len(h)), torch.zeros(len(h))])
        net.train(); opt.zero_grad()
        Fn.binary_cross_entropy_with_logits(net(*norm_adj(g, n, kind), torch.tensor(q)), y).backward()
        opt.step()
        if ep % 5 == 4:
            net.eval()
            with torch.no_grad():
                loss = Fn.binary_cross_entropy_with_logits(net(*Mv, vp), vy).item()
            if loss < best - 1e-4: best, state, bad = loss, copy.deepcopy(net.state_dict()), 0
            else: bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():                                     # predict with all known links
        return torch.sigmoid(net(*norm_adj(pos, n, kind), torch.tensor(eval_pairs))).numpy()
