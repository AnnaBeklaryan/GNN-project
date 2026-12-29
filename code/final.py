"""Step 3: train the chosen ensemble on all known links and write the Kaggle file."""
from experiments import *
from gnn import fit_predict
import torch

if __name__ == "__main__":
    DATA, CACHE, OUT, FILE = sys.argv[1:5]
    torch.set_num_threads(1)
    X, pos, neg, test = load(DATA)
    cfg = json.load(open(f"{OUT}/best_models.json"))
    sel = cols_of(json.load(open(f"{OUT}/selected_features.json"))["selected"])
    parts = [np.load(f"{CACHE}/final{i}.npz") for i in range(4)]
    F, y = np.vstack([p["F"] for p in parts]), np.concatenate([p["y"] for p in parts])
    Ft = np.load(f"{CACHE}/test.npy")
    total = 0
    for name in cfg["ensemble"]:
        b = cfg["best"][name]
        if name == "GNN":       # average 5 random starts to reduce the variance of training
            s = np.mean([fit_predict(X, pos, neg, test, seed=i, **b["params"]) for i in range(5)], 0)
        else:
            j = [ALL.index(c) for c in (ALL if b["features"] == "all" else sel)]
            s = score(make(name, b["params"]).fit(F[:, j], y), Ft[:, j])
        total = total + to_rank(s)
    # Training pairs are exactly half links, half non-links, so the top half is labelled 1.
    pred = (total > np.median(total)).astype(int)
    pd.DataFrame({"ID": range(len(pred)), "Predicted": pred}).to_csv(FILE, index=False)
    print("wrote", FILE, "links:", pred.sum(), "of", len(pred))
