"""Step 4: two extra experiments on the same 16 splits (they do not change the submission).

a) Twice as many training rounds (12 instead of 6) for the feature-based models.
b) A stronger GNN: GraphSAGE whose decoder also receives our hand-made pair features, in the
   spirit of BUDDY (Chamberlain et al. 2023). The MLP is the same network without the graph layers.

Usage: python3 extra_experiments.py DATA CACHE OUT
"""
from experiments import *
from gnn import *

ROUNDS, K = 12, 330
COLS = [ALL.index(f) for g, fs in GROUPS.items() if g != "text_graph" for f in fs]
BASE_MODELS = ["Logistic regression", "Random forest", "LightGBM"]


def build(s):
    """Training rounds of split s: features, pairs and the graph of every round."""
    X, pos, neg, _ = load(DATA); n, text = len(X), TextStats(X)
    z = np.load(f"{CACHE}/split{s}.npz"); rng = np.random.default_rng(5000 + s)
    order = rng.permutation(len(z["tneg"])); F, Q, G = [], [], []
    for r in range(ROUNDS):
        kept, hidden = hide_edges(z["kept"], n, K, rng)
        q = np.vstack([hidden, z["tneg"][order[r * K:(r + 1) * K]]])
        F.append(GraphFeatures(adjacency(kept, n), text)(q)); Q.append(q); G.append(kept)
    np.savez(f"{CACHE}/extra{s}.npz", F=np.array(F), Q=np.array(Q), K=np.array(G))


class PairNet(nn.Module):
    def __init__(self, nf, dim=32, drop=0.5, use_graph=True):
        super().__init__()
        self.use_graph, self.drop = use_graph, drop
        self.inp = nn.Linear(1, dim)
        self.l1, self.l2 = nn.Linear(2 * dim, dim), nn.Linear(2 * dim, dim)
        self.dec = nn.Sequential(nn.Linear(nf + (2 * dim if use_graph else 0), 2 * dim),
                                 nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * dim, 1))

    def forward(self, M, logd, q, F):
        if self.use_graph:
            h = self.inp(logd)
            h = Fn.dropout(Fn.relu(self.l1(torch.cat([h, torch.sparse.mm(M, h)], 1))), self.drop, self.training)
            h = Fn.relu(self.l2(torch.cat([h, torch.sparse.mm(M, h)], 1)))
            a, b = h[q[:, 0]], h[q[:, 1]]
            F = torch.cat([F, a * b, a + b], 1)
        return self.dec(F).squeeze(1)


def train_net(z, e, use_graph, seed, n):
    """Train on rounds 1-10; rounds 11-12 decide when to stop. Returns validation scores."""
    torch.manual_seed(seed); torch.set_num_threads(1)
    F = e["F"][:, :, COLS].astype(np.float32); f = F[:10].reshape(-1, len(COLS))
    mu, sd = f.mean(0), f.std(0) + 1e-6
    scale = lambda a: torch.tensor(np.clip((a - mu) / sd, -5, 5), dtype=torch.float32)
    y = torch.cat([torch.ones(K), torch.zeros(K)])
    data = [(*norm_adj(k, n, "sage"), torch.tensor(q), scale(x)) for k, q, x in zip(e["K"], e["Q"], F)]
    net = PairNet(len(COLS), use_graph=use_graph)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    loss = Fn.binary_cross_entropy_with_logits; best, state, bad = 9, None, 0
    for ep in range(60):
        net.train()
        for i in np.random.default_rng(seed * 100 + ep).permutation(10):
            opt.zero_grad(); loss(net(*data[i]), y).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            l = np.mean([loss(net(*data[i]), y).item() for i in (10, 11)])
        if l < best - 1e-4: best, state, bad = l, copy.deepcopy(net.state_dict()), 0
        else: bad += 1
        if bad >= 6: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return net(*norm_adj(z["kept"], n, "sage"), torch.tensor(z["val"]), scale(z["Fv"][:, COLS])).numpy()


def evaluate_split(s):
    n = len(load(DATA)[0]); z = np.load(f"{CACHE}/split{s}.npz"); e = dict(np.load(f"{CACHE}/extra{s}.npz"))
    params = json.load(open(f"{OUT}/best_models.json"))["best"]
    F = e["F"].reshape(-1, e["F"].shape[2])[:, COLS]; y = np.tile(np.r_[np.ones(K), np.zeros(K)], ROUNDS)
    P = {f"{m}, 12 rounds": score(make(m, params[m]["params"]).fit(F, y), z["Fv"][:, COLS]) for m in BASE_MODELS}
    P["Average of these three"] = sum(to_rank(p) for p in P.values())
    for name, g in (("MLP on pair features", False), ("GraphSAGE + pair features", True)):
        P[name] = np.mean([to_rank(train_net(z, e, g, r, n)) for r in range(3)], 0)
    P["Average of three + GraphSAGE"] = P["Average of these three"] + to_rank(P["GraphSAGE + pair features"])
    return {k: metrics(z["yv"], p) for k, p in P.items()}


if __name__ == "__main__":
    DATA, CACHE, OUT = sys.argv[1:4]
    with Pool(4) as pool:
        pool.map(build, range(16), chunksize=1)
        R = pool.map(evaluate_split, range(16), chunksize=1)
    pd.DataFrame([(k, i + 1, *R[i][k]) for k in R[0] for i in range(8, 16)],
                 columns=["model", "split", "AUC", "accuracy"]).to_csv(
        f"{OUT}/split_scores_extra.csv", index=False, float_format="%.4f")
    rows = []
    for k in R[0]:
        a = np.array([r[k] for r in R]); rows.append((k, *a[:8].mean(0), *a[8:].mean(0), *a[8:].std(0)))
    df = pd.DataFrame(rows, columns=["model", "tune_AUC", "tune_acc", "report_AUC", "report_acc", "sd_AUC", "sd_acc"])
    df.to_csv(f"{OUT}/extra_experiments.csv", index=False, float_format="%.4f"); print(df.round(4).to_string())
