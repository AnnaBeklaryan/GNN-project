"""Step 5: write report/numbers.tex from the result files, so the report always matches them."""
import sys, json
import pandas as pd

R, OUT = sys.argv[1:3]
fe = pd.read_csv(f"{R}/feature_experiments.csv").set_index(["model", "features"]).AUC
mc = pd.read_csv(f"{R}/model_comparison.csv").set_index("model")
tr = pd.read_csv(f"{R}/train_auc.csv").set_index("model").train_AUC
tu = pd.read_csv(f"{R}/tuning.csv")
best = {k: v["params"] for k, v in json.load(open(f"{R}/best_models.json"))["best"].items()}
removed = json.load(open(f"{R}/selected_features.json"))["removed"]
gnn = tu[tu.model == "GNN"]
f = lambda x: f"{x:.3f}"
M = ("LightGBM", "Logistic regression")
names = dict(degree="Degree", neighbourhood="Neighbourhood", embedding="Embedding",
             text_pair="Text pair", text_node="Text node", text_graph="Text-graph")
names = {k: names.get(k, "Global") for k in
         ("degree", "neighbourhood", "global", "embedding", "text_pair", "text_node", "text_graph")}
rows = [" & ".join([v] + [f(fe[m, a + k]) for m in M for a in ("only ", "without ")]) for k, v in names.items()]
rows[-1] += r" \\ \midrule" + "\n" + " & ".join(
    ["All graph groups"] + [f(fe[m, a]) for m in M for a in ("all graph groups", "all text groups")])
rows.append(" & ".join(["All seven groups"] + [x for m in M for x in (f(fe[m, "all"]), "--")]))
extra = pd.read_csv(f"{R}/extra_experiments.csv").set_index("model")
mr = []
for m in ("Logistic regression", "SVM (RBF)", "Random forest", "LightGBM", "GNN", "Ensemble"):
    q = mc.loc[m]
    name = "GNN (GraphSAGE)" if m == "GNN" else m
    mr.append(f"{name} & {f(tr[m]) if m in tr else '--'} & {f(q.tune_AUC)} & {f(q.report_AUC)} & "
              f"${q.report_acc:.3f} \\pm {q.sd_acc:.3f}$")
    if m == "GNN":
        q = extra.loc["GraphSAGE + pair features"]
        mr.append(f"GraphSAGE + pair features & -- & {f(q.tune_AUC)} & {f(q.report_AUC)} & "
                  f"${q.report_acc:.3f} \\pm {q.sd_acc:.3f}$")
avg = extra.loc["Average of these three"]
text = gnn.parameters.str.contains('"use_text": true')
cmd = {
    "FeatureRows": " \\\\\n".join(rows) + r" \\", "ModelRows": " \\\\\n".join(mr) + r" \\",
    "MlpAuc": f(extra.loc["MLP on pair features"].report_AUC),
    "AvgTune": f(avg.tune_AUC), "AvgFinal": f(avg.report_AUC), "AvgAcc": f(avg.report_acc),
    "AucAll": f(fe["LightGBM", "all"]), "AucSel": f(removed[-1][1]),
    "LrC": best["Logistic regression"]["C"], "SvmC": best["SVM (RBF)"]["C"], "SvmG": best["SVM (RBF)"]["gamma"],
    "RfLeaf": best["Random forest"]["min_samples_leaf"], "RfFeat": best["Random forest"]["max_features"],
    "LgbTrees": best["LightGBM"]["n_estimators"], "LgbLeaves": best["LightGBM"]["num_leaves"],
    "GnnDrop": best["GNN"]["dropout"], "GnnDim": best["GNN"]["dim"],
    "GnnText": f(gnn[text].AUC.max()), "GnnNoText": f(gnn[~text].AUC.max()),
}
with open(OUT, "w") as h:
    h.write("% Written by code/make_numbers.py from the files in results/.\n")
    for k, v in cmd.items():
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
