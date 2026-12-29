"""Step 2: feature experiments, model tuning and model comparison.

Every CHOICE (features, parameters, ensemble) uses splits 0-7. The final comparison is
reported on splits 8-15, which played no part in the choices. We choose by AUC (less noisy)
and also report accuracy, labelling the top half of the scores as links (classes are balanced).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys, json, warnings, itertools
warnings.filterwarnings("ignore"); os.environ["PYTHONWARNINGS"] = "ignore"
from multiprocessing import Pool
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from common import *

TUNE, REPORT = range(0, 8), range(8, 16)


def make(name, p):
    if name == "Logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **p))
    if name == "SVM (RBF)":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", **p))
    if name == "Random forest":
        return RandomForestClassifier(400, random_state=0, n_jobs=1, **p)
    return lgb.LGBMClassifier(learning_rate=0.03, subsample=0.7, subsample_freq=1, random_state=0,
                              n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True, **p)


grid = lambda **k: [dict(zip(k, c)) for c in itertools.product(*k.values())]
GRIDS = {
    "Logistic regression": grid(C=[0.003, 0.03, 0.3, 3]),
    "SVM (RBF)": grid(C=[0.3, 1, 3], gamma=[0.003, 0.01, 0.03]),
    "Random forest": grid(min_samples_leaf=[3, 10, 25], max_features=[0.15, 0.4]),
    "LightGBM": grid(n_estimators=[100, 200, 400], num_leaves=[4, 8, 16],
                     min_child_samples=[40], colsample_bytree=[0.3]),
}
GNN_GRID = grid(kind=["gcn", "sage"], use_text=[False, True], dropout=[0.3, 0.6], dim=[32, 64])


def score(clf, F):
    return clf.decision_function(F) if hasattr(clf, "decision_function") else clf.predict_proba(F)[:, 1]


def metrics(y, p):
    return roc_auc_score(y, p), float(((p > np.median(p)) == y).mean())


def to_rank(p):
    """Scores of different models live on different scales, so we average ranks in [0,1]."""
    return np.argsort(np.argsort(p, kind="stable"), kind="stable") / (len(p) - 1)


def run(task):
    """Fit one configuration on one split; returns validation scores."""
    name, p, cols, s = task
    z = np.load(f"{CACHE}/split{s}.npz")
    if name == "GNN":
        import torch; torch.set_num_threads(1)
        from gnn import fit_predict
        return fit_predict(load(DATA)[0], z["kept"], z["tneg"], z["val"], seed=s, **p)
    j = [ALL.index(c) for c in cols]
    return score(make(name, p).fit(z["F"][:, j], z["y"]), z["Fv"][:, j])


def train_auc(task):
    """AUC on the model's own training rows; the gap to the validation AUC shows overfitting."""
    name, p, cols, s = task
    z = np.load(f"{CACHE}/split{s}.npz"); F = z["F"][:, [ALL.index(c) for c in cols]]
    return roc_auc_score(z["y"], score(make(name, p).fit(F, z["y"]), F))


def evaluate(pool, configs, splits):
    """configs: list of (name, params, columns). Returns scores[c][s] and mean metrics."""
    out = pool.map(run, [(n, p, c, s) for n, p, c in configs for s in splits], chunksize=1)
    y = {s: np.load(f"{CACHE}/split{s}.npz")["yv"] for s in splits}
    res = []
    for i in range(len(configs)):
        P = dict(zip(splits, out[i * len(splits):(i + 1) * len(splits)]))
        m = np.array([metrics(y[s], P[s]) for s in splits])
        res.append((P, m.mean(0), m.std(0)))
    return res


def cols_of(groups):
    return [f for g in groups for f in GROUPS[g]]


BASE = ("LightGBM", dict(n_estimators=200, num_leaves=8, min_child_samples=40, colsample_bytree=0.3))


def features(pool):
    gs = list(GROUPS)
    txt = [g for g in gs if g.startswith("text")]
    sets = {"all": gs, "all graph groups": [g for g in gs if g not in txt], "all text groups": txt, **{f"only {g}": [g] for g in gs},
            **{f"without {g}": [x for x in gs if x != g] for g in gs}}
    rows = []
    for m in (BASE, ("Logistic regression", dict(C=0.03))):
        for (k, _), r in zip(sets.items(), evaluate(pool, [(*m, cols_of(v)) for v in sets.values()], TUNE)):
            rows.append((m[0], k, *r[1]))
    # Greedy backward elimination of whole groups
    cur = gs; best = [r for r in rows if r[0] == "LightGBM" and r[1] == "all"][0][2]; steps = []
    while len(cur) > 1:
        cand = [[x for x in cur if x != g] for g in cur]
        a = [r[1][0] for r in evaluate(pool, [(*BASE, cols_of(c)) for c in cand], TUNE)]
        i = int(np.argmax(a))
        if a[i] < best: break
        steps.append((cur[i], a[i])); best, cur = a[i], cand[i]
    df = pd.DataFrame(rows, columns=["model", "features", "AUC", "accuracy"])
    df.to_csv(f"{OUT}/feature_experiments.csv", index=False, float_format="%.4f")
    json.dump(dict(selected=cur, removed=steps), open(f"{OUT}/selected_features.json", "w"), indent=1)
    print(df.to_string()); print("selected", cur, steps)


def models(pool):
    sel = cols_of(json.load(open(f"{OUT}/selected_features.json"))["selected"])
    rows, best = [], {}
    for name, g in {**GRIDS, "GNN": GNN_GRID}.items():
        fs = [("-", None)] if name == "GNN" else [("all", ALL), ("selected", sel)]
        conf = [(name, p, c) for _, c in fs for p in g]; lab = [l for l, _ in fs for _ in g]
        r = evaluate(pool, conf, TUNE)
        for c, l, x in zip(conf, lab, r):
            rows.append((name, json.dumps(c[1]), l, *x[1]))
        i = int(np.argmax([x[1][0] for x in r]))
        best[name] = dict(params=conf[i][1], features=lab[i]); T[name] = r[i][0]
    pd.DataFrame(rows, columns=["model", "parameters", "features", "AUC", "accuracy"]).to_csv(
        f"{OUT}/tuning.csv", index=False, float_format="%.4f")
    # Ensemble: greedy choice of members on the tuning splits
    y = {s: np.load(f"{CACHE}/split{s}.npz")["yv"] for s in range(16)}
    blend = lambda P, ms, S: np.array([metrics(y[s], sum(to_rank(P[m][s]) for m in ms)) for s in S])
    ms, b = [], 0
    while len(ms) < len(T):
        c = {m: blend(T, ms + [m], TUNE)[:, 0].mean() for m in T if m not in ms}
        m = max(c, key=c.get)
        if c[m] <= b: break
        ms.append(m); b = c[m]
    # Final comparison on the report splits
    conf = [(n, v["params"], None if n == "GNN" else (ALL if v["features"] == "all" else sel)) for n, v in best.items()]
    gap = []
    for c in conf:
        if c[0] != "GNN":
            gap.append((c[0], np.mean(pool.map(train_auc, [(*c, s) for s in REPORT], chunksize=1))))
    pd.DataFrame(gap, columns=["model", "train_AUC"]).to_csv(f"{OUT}/train_auc.csv", index=False, float_format="%.4f")
    r = evaluate(pool, conf, REPORT); R = {n: x[0] for n, x in zip(best, r)}
    tab, per_split = [], []
    for n in list(best) + ["Ensemble"]:
        mem = ms if n == "Ensemble" else [n]
        t, q = blend(T, mem, TUNE), blend(R, mem, REPORT)
        per_split += [(n, k + 9, *m) for k, m in enumerate(q)]
        tab.append((n, *t.mean(0), *q.mean(0), *q.std(0)))
    df = pd.DataFrame(tab, columns=["model", "tune_AUC", "tune_acc", "report_AUC", "report_acc", "sd_AUC", "sd_acc"])
    df.to_csv(f"{OUT}/model_comparison.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_split, columns=["model", "split", "AUC", "accuracy"]).to_csv(
        f"{OUT}/split_scores.csv", index=False, float_format="%.4f")      # used by the figures
    json.dump(dict(best=best, ensemble=ms), open(f"{OUT}/best_models.json", "w"), indent=1)
    print(df.round(4).to_string()); print(json.dumps(best, indent=1)); print("ensemble", ms)


if __name__ == "__main__":
    DATA, CACHE, OUT = sys.argv[1:4]
    os.makedirs(OUT, exist_ok=True); T = {}
    with Pool(4) as pool:
        if "features" in sys.argv[4:]: features(pool)
        if "models" in sys.argv[4:]: models(pool)
