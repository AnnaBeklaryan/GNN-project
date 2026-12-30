"""Final method: use the unlabelled test pairs, and predict in several passes.

Idea
----
Non-links look like random pairs, but links gather around popular actors. So the list of pairs we
are asked about is itself informative, even without labels. We put all asked pairs ("candidates")
in a second graph next to the known links:

* pass 0: features of the known graph only (for comparison);
* pass 1: adds features of the candidate graph, where every candidate counts the same;
* pass 2-5: every candidate becomes a link weighted by its predicted probability from the pass
  before, and the graph features are computed again.

The final score is the average rank of passes 3-5. No test label is used anywhere. The links that
train the model are hidden from the graph and mixed into the candidates, so they look like test pairs,
and their weights come from row-level out-of-fold predictions. A pair sampled in multiple rounds
can occur in different folds; the procedure does not enforce pair-level independence.

Splits 1-8 were used to choose the number of rounds (6) and passes (ranks of passes 3-5 are
combined), splits 9-16 only to report.

Usage: python3 transductive.py DATA RESULTS SUBMISSION_FILE [WORKERS]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys, warnings
warnings.filterwarnings("ignore"); os.environ["PYTHONWARNINGS"] = "ignore"
from multiprocessing import Pool
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *

K, ROUNDS, LAST_PASS, AVERAGED, SEEDS = 330, 6, 5, (3, 4, 5), 4


def to_rank(p):
    return np.argsort(np.argsort(p)) / (len(p) - 1)


def weighted_adjacency(edges, w, n):
    keep = edges[:, 0] != edges[:, 1]
    e, w = edges[keep], w[keep]
    A = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return A + A.T


def at(M, u, v):
    return np.asarray(M[u, v]).ravel()


def graph_features(A, pairs, own):
    """Pair features on a weighted graph. `own` is the weight of each pair's own link in A;
    it is taken out of the two degrees."""
    n = A.shape[0]; u, v = pairs[:, 0], pairs[:, 1]
    mn = lambda a: np.minimum(a[u], a[v])
    mx = lambda a: np.maximum(a[u], a[v])
    d = np.asarray(A.sum(1)).ravel()
    own = np.where(u == v, 0, own); du, dv = d[u] - own, d[v] - own
    lo, hi = np.minimum(du, dv), np.maximum(du, dv)
    inv = 1 / np.maximum(d, 0.5); D = sp.diags(inv)
    cn = at(A @ A, u, v)
    nb = np.asarray(A @ d) * inv                                       # mean degree of the neighbours
    l3 = at(A @ D @ A @ D @ A, u, v)                                   # paths of length 3
    P = (D @ A).toarray().astype(np.float32)
    R = np.linalg.inv(np.eye(n, dtype=np.float32) - .85 * P) * .15     # personalised PageRank
    a, b = np.log(R[u, v] + 1e-8), np.log(R[v, u] + 1e-8)
    pr = np.log(R.mean(0) * n)
    Dh = sp.diags(np.sqrt(inv))
    U, s, _ = svds(Dh @ A @ Dh, k=32, v0=np.ones(n) / np.sqrt(n))
    E = U * np.sqrt(np.abs(s)); En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    return np.column_stack([
        np.log1p(lo), np.log1p(hi), np.log1p(lo * hi), cn, cn / np.maximum(du + dv - cn, 1),
        at(A @ sp.diags(1 / np.log(d + 2)) @ A, u, v), at(A @ D @ A, u, v), mn(nb), mx(nb), l3,
        a + b, np.minimum(a, b), mn(pr), mx(pr), (E[u] * E[v]).sum(1), (En[u] * En[v]).sum(1)])


def candidate_features(A, C, pairs):
    """How often the two actors appear in OTHER candidate pairs, and paths that use candidates."""
    u, v = pairs[:, 0], pairs[:, 1]
    d = np.asarray(A.sum(1)).ravel(); c = np.asarray(C.sum(1)).ravel() - 1
    W = sp.diags(1 / np.log(d + c + 3)); AC = A @ W @ C; ratio = c / (d + 1)
    return np.column_stack([
        np.minimum(c[u], c[v]), np.maximum(c[u], c[v]), c[u] + c[v], at(AC, u, v) + at(AC, v, u),
        at(C @ W @ C, u, v), np.minimum(ratio[u], ratio[v]), np.maximum(ratio[u], ratio[v])])


def fit_predict(F, y, Q):
    """Average probability of logistic regression, random forest and LightGBM."""
    models = (
        make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)),
        RandomForestClassifier(200, min_samples_leaf=10, max_features=.15, random_state=0),
        lgb.LGBMClassifier(n_estimators=250, num_leaves=4, learning_rate=.03, subsample=.7, subsample_freq=1,
                           colsample_bytree=.3, min_child_samples=40, random_state=0, n_jobs=1, verbose=-1))
    return np.mean([m.fit(F, y).predict_proba(Q)[:, 1] for m in models], 0)


def one_pass(F, y):
    """F: one table per round, training rows first. Returns the scores of the other rows averaged over
    the rounds, and per round the scores of all rows (training rows by 4-fold cross-validation)."""
    L = len(y); Y = np.tile(y, len(F))
    train, rest = np.vstack([f[:L] for f in F]), np.vstack([f[L:] for f in F])
    p = fit_predict(train, Y, rest).reshape(len(F), -1)
    oof = np.zeros(len(train))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=0).split(train, Y):
        oof[b] = fit_predict(train[a], Y[a], train[b])
    return p.mean(0), [np.r_[o, q] for o, q in zip(oof.reshape(len(F), L), p)]


def predict(X, known, neg, asked, others, rng):
    """Scores for the pairs in `asked`, for every pass. `others` are more unlabelled candidates."""
    n = len(X); X = X[:, X.sum(0) > 0]
    T = X * np.log(n / X.sum(0)); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    y = np.r_[np.ones(K), np.zeros(K)]; order = rng.permutation(len(neg)); rounds = []
    for r in range(ROUNDS):
        kept, hidden = hide_edges(known, n, K, rng)
        cand = np.vstack([hidden, neg[order[r * K:(r + 1) * K]], asked, others])
        A, C = adjacency(kept, n), adjacency(cand, n); u, v = cand[:, 0], cand[:, 1]
        base = np.c_[graph_features(A, cand, 0.), (T[u] * T[v]).sum(1), (X[u] * X[v]).sum(1), u == v]
        rounds.append((A, cand, base, np.c_[base, candidate_features(A, C, cand)]))
    m = len(asked); out = {"pass 0": one_pass([r[2] for r in rounds], y)[0][:m]}
    p, soft = one_pass([r[3] for r in rounds], y); out["pass 1"] = p[:m]
    for i in range(2, LAST_PASS + 1):
        F = [np.c_[f, graph_features(A + weighted_adjacency(cand, w, n), cand, w), w]
             for (A, cand, _, f), w in zip(rounds, soft)]
        p, soft = one_pass(F, y); out[f"pass {i}"] = p[:m]
    out["final (average of passes 3-5)"] = sum(to_rank(out[f"pass {i}"]) for i in AVERAGED)
    return out


def job(task):
    kind, s = task
    X, pos, neg, test = load(DATA)
    if kind == "test":
        return predict(X, pos, neg, test, np.empty((0, 2), int), np.random.default_rng(5000 + s))
    rng = np.random.default_rng(1000 + s)                 # the same validation pairs as in build_tables.py
    known, hidden = hide_edges(pos, len(X), K, rng)
    p = rng.permutation(len(neg)); val = np.vstack([hidden, neg[p[:K]]])
    y = np.r_[np.ones(K), np.zeros(K)]
    scores = predict(X, known, neg[p[K:]], val, test, rng)
    return {k: (roc_auc_score(y, q), ((q > np.median(q)) == y).mean()) for k, q in scores.items()}


if __name__ == "__main__":
    DATA, OUT, FILE = sys.argv[1:4]; workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    with Pool(workers) as pool:
        R = pool.map(job, [("split", s) for s in range(16)] + [("test", s) for s in range(SEEDS)], chunksize=1)
    splits, tests = R[:16], R[16:]
    pd.DataFrame([(k, i + 1, *r[k]) for k in splits[0] for i, r in enumerate(splits)],
                 columns=["model", "split", "AUC", "accuracy"]).to_csv(
        f"{OUT}/split_scores_transductive.csv", index=False, float_format="%.4f")
    rows = []
    for k in splits[0]:
        a = np.array([r[k] for r in splits]); rows.append((k, *a[:8].mean(0), *a[8:].mean(0), *a[8:].std(0)))
    df = pd.DataFrame(rows, columns=["model", "tune_AUC", "tune_acc", "report_AUC", "report_acc", "sd_AUC", "sd_acc"])
    df.to_csv(f"{OUT}/transductive.csv", index=False, float_format="%.4f"); print(df.round(4).to_string())
    total = sum(t["final (average of passes 3-5)"] for t in tests)
    pred = np.zeros(len(total), int); pred[np.argsort(-total, kind="stable")[:len(total) // 2]] = 1
    pd.DataFrame({"ID": range(len(pred)), "Predicted": pred}).to_csv(FILE, index=False)
    print("wrote", FILE, "links:", pred.sum(), "of", len(pred))
