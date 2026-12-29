"""Data loading, leak-free edge hiding, and the feature library.

Key idea
--------
A known link (u,v) is part of the training graph, so features such as "number of
common neighbours" or "degree" change if the link itself is left in the graph.
We therefore always HIDE a group of known links, compute features on the graph
that remains, and only then use the hidden links as positive examples.

The provided graph is connected even after the organisers deleted the test links,
so links were only deleted when the graph stayed connected. We copy that rule
when we hide links, so that our training examples look like the test examples.
"""
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path, connected_components
from scipy.sparse.linalg import svds


def load(data_dir):
    """Return X (n x keywords), positive pairs, negative pairs, test pairs (as row indices)."""
    info = pd.read_csv(f"{data_dir}/node_information.csv", header=None)
    index = {node: i for i, node in enumerate(info[0])}
    X = info.iloc[:, 1:].to_numpy(np.float32)
    train = np.loadtxt(f"{data_dir}/train.txt", dtype=int)
    test = np.loadtxt(f"{data_dir}/test.txt", dtype=int)
    to_idx = lambda a: np.array([[index[u], index[v]] for u, v in a.tolist()])
    pairs, y = to_idx(train[:, :2]), train[:, 2]
    return X, pairs[y == 1], pairs[y == 0], to_idx(test[:, :2])


def adjacency(edges, n):
    """Symmetric 0/1 adjacency. Self-loops are dropped (handled by the is_self feature)."""
    e = edges[edges[:, 0] != edges[:, 1]]
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T
    A.data[:] = 1.0
    return A


def hide_edges(pos, n, k, rng):
    """Split pos into (kept, hidden): k random links are hidden, never disconnecting the graph.

    Links get a random order; a random spanning tree is kept, and the first k links outside
    the tree are hidden. This equals deleting links one by one and skipping any deletion
    that would disconnect the graph (reverse-delete algorithm).
    """
    order = rng.permutation(len(pos))
    rank = np.empty(len(pos)); rank[order] = np.arange(len(pos))
    loop = pos[:, 0] == pos[:, 1]
    lo, hi = pos.min(1), pos.max(1)
    # Links late in the order get a small weight, so the minimum tree prefers to keep them.
    W = sp.coo_matrix(((len(pos) - rank)[~loop], (lo[~loop], hi[~loop])), shape=(n, n)).tocsr()
    T = minimum_spanning_tree(W).tocoo()
    tree = set(zip(T.row.tolist(), T.col.tolist()))
    free = np.array([l or (a, b) not in tree for a, b, l in zip(lo.tolist(), hi.tolist(), loop)])
    hidden = [i for i in order if free[i]][:k]
    mask = np.zeros(len(pos), bool); mask[hidden] = True
    return pos[~mask], pos[mask]


# ---------------------------------------------------------------- features
GROUPS = {
    "degree": ["is_self", "deg_sum", "deg_min", "deg_max", "pref_attach"],
    "neighbourhood": ["common_nb", "jaccard", "adamic_adar", "resource_alloc",
                      "clust_min", "clust_max", "nbdeg_min", "nbdeg_max", "core_min", "core_max"],
    "global": ["path_len", "ppr_sum", "ppr_min", "katz", "l3", "pagerank_min", "pagerank_max"],
    "embedding": ["svd_dot", "svd_cos", "lap_dist"],
    "text_pair": ["kw_common", "kw_jaccard", "tfidf_cos", "lsa_cos", "kw_rarest"],
    "text_node": ["kw_count_min", "kw_count_max", "kw_count_diff", "same_text"],
    "text_graph": ["nbtext_min", "nbtext_max", "nbtext_both", "textnb_link"],
}
ALL = [f for g in GROUPS.values() for f in g]


class TextStats:
    """Everything that depends on the keywords only (computed once)."""
    def __init__(self, X):
        X = X[:, X.sum(0) > 0]
        n = len(X)
        self.X = X
        self.count = X.sum(1)
        self.idf = np.log(n / X.sum(0))
        T = X * self.idf
        self.T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        self.common = X @ X.T
        self.S = self.T @ self.T.T
        U, s, _ = np.linalg.svd(self.T, full_matrices=False)
        L = U[:, :50] * s[:50]
        self.lsa = L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-9)


def _core(A):
    import networkx as nx
    c = nx.core_number(nx.from_scipy_sparse_array(A))
    return np.array([c[i] for i in range(A.shape[0])], float)


class GraphFeatures:
    """Computes all pair features for one fixed graph A (hidden links already removed)."""
    def __init__(self, A, text):
        self.A, self.t = A, text
        n = A.shape[0]
        d = np.asarray(A.sum(1)).ravel(); self.d = d
        inv = 1 / np.maximum(d, 1)
        self.dense = A.toarray().astype(np.float32)
        two = (A @ A).toarray(); self.cn = two
        w = np.where(d > 1, 1 / np.log(np.maximum(d, 2)), 0)
        self.aa = (A @ sp.diags(w) @ A).toarray()
        self.ra = (A @ sp.diags(inv) @ A).toarray()
        tri = np.asarray(A.multiply(A @ A).sum(1)).ravel()
        self.clust = np.where(d > 1, tri / np.maximum(d * (d - 1), 1), 0)
        self.nbdeg = np.asarray(A @ d) * inv
        self.core = _core(A)
        self.path = shortest_path(A, unweighted=True, directed=False)
        P = (sp.diags(inv) @ A).toarray()
        I = np.eye(n)
        self.ppr = 0.15 * np.linalg.inv(I - 0.85 * P)          # row u: restart at u
        self.pr = self.ppr.mean(0) * n
        self.kz = np.linalg.inv(I - 0.02 * self.dense) - I
        Dh = sp.diags(np.sqrt(inv)); An = Dh @ A @ Dh
        self.l3 = (An @ An @ An).toarray()
        v0 = np.ones(n) / np.sqrt(n)
        U, s, _ = svds(An, k=32, v0=v0)
        self.emb = U * np.sqrt(s)
        self.embn = self.emb / np.maximum(np.linalg.norm(self.emb, axis=1, keepdims=True), 1e-9)
        self.lap = U
        self.nbS = np.asarray(sp.diags(inv) @ (A @ text.S))      # mean similarity of u's neighbours to v
        # links between v and the actors whose text looks like u's text
        K = np.where(text.S > 0.5, text.S, 0); np.fill_diagonal(K, 0)
        K = K / np.maximum(K.sum(1, keepdims=True), 1e-9)
        self.tnb = np.asarray((A @ K.T).T)

    def __call__(self, pairs):
        u, v = pairs[:, 0], pairs[:, 1]
        t, d = self.t, self.d
        mn = lambda a: np.minimum(a[u], a[v])
        mx = lambda a: np.maximum(a[u], a[v])
        f = {}
        f["is_self"] = (u == v).astype(float)
        ld = np.log1p(d)
        f["deg_sum"] = ld[u] + ld[v]; f["deg_min"] = mn(ld); f["deg_max"] = mx(ld)
        f["pref_attach"] = np.log1p(d[u] * d[v])
        f["common_nb"] = self.cn[u, v]
        f["jaccard"] = self.cn[u, v] / np.maximum(d[u] + d[v] - self.cn[u, v], 1)
        f["adamic_adar"] = self.aa[u, v]; f["resource_alloc"] = self.ra[u, v]
        f["clust_min"] = mn(self.clust); f["clust_max"] = mx(self.clust)
        nb = np.log1p(self.nbdeg); f["nbdeg_min"] = mn(nb); f["nbdeg_max"] = mx(nb)
        f["core_min"] = mn(self.core); f["core_max"] = mx(self.core)
        f["path_len"] = self.path[u, v]
        a, b = np.log(self.ppr[u, v] + 1e-9), np.log(self.ppr[v, u] + 1e-9)
        f["ppr_sum"] = a + b; f["ppr_min"] = np.minimum(a, b)
        f["katz"] = np.log(np.maximum(self.kz[u, v], 0) + 1e-9)
        f["l3"] = self.l3[u, v]
        lp = np.log(self.pr); f["pagerank_min"] = mn(lp); f["pagerank_max"] = mx(lp)
        f["svd_dot"] = (self.emb[u] * self.emb[v]).sum(1)
        f["svd_cos"] = (self.embn[u] * self.embn[v]).sum(1)
        f["lap_dist"] = np.linalg.norm(self.lap[u] - self.lap[v], axis=1)
        c = t.common[u, v]
        f["kw_common"] = c; f["kw_jaccard"] = c / np.maximum(t.count[u] + t.count[v] - c, 1)
        f["tfidf_cos"] = t.S[u, v]; f["lsa_cos"] = (t.lsa[u] * t.lsa[v]).sum(1)
        f["kw_rarest"] = (t.X[u] * t.X[v] * t.idf).max(1)
        f["kw_count_min"] = mn(t.count); f["kw_count_max"] = mx(t.count)
        f["kw_count_diff"] = abs(t.count[u] - t.count[v])
        f["same_text"] = (t.S[u, v] > 0.999).astype(float)
        x, z = self.nbS[u, v], self.nbS[v, u]
        f["nbtext_min"] = np.minimum(x, z); f["nbtext_max"] = np.maximum(x, z)
        f["nbtext_both"] = x + z
        f["textnb_link"] = self.tnb[u, v] + self.tnb[v, u]
        return np.column_stack([f[k] for k in ALL])


def training_table(pos, neg, n, text, rng, rounds, k):
    """Leak-free training rows: `rounds` times, hide k links and describe them (plus negatives)
    on the graph that remains. Returns features, labels and pair ids."""
    F, y = [], []
    for _ in range(rounds):
        kept, hidden = hide_edges(pos, n, k, rng)
        g = GraphFeatures(adjacency(kept, n), text)
        ns = neg[rng.choice(len(neg), len(hidden), replace=False)]
        F += [g(hidden), g(ns)]
        y += [np.ones(len(hidden)), np.zeros(len(ns))]
    return np.vstack(F), np.concatenate(y)
