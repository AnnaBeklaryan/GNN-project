# Predicting missing links in an actor network

Kaggle challenge of the ASDS Graph Neural Networks course.
Team **Two Minions**: Anna Beklaryan and Nane Hakhverdyan.

Two actors are linked if they appear on the same Wikipedia page. Some links were deleted
from the graph. The task is to say, for 3,498 pairs of actors, if there was a link or not.

The full explanation is in [report/report.pdf](report/report.pdf).

![Model comparison](report/figures/model_comparison.png)

## Results

Average over our 8 final validation splits (splits 9-16 in the report):

| Model | AUC | Accuracy |
|---|---|---|
| Logistic regression | 0.880 | 0.798 |
| SVM (RBF) | 0.880 | 0.797 |
| Random forest | 0.882 | 0.805 |
| LightGBM | 0.883 | 0.803 |
| GNN (GraphSAGE) | 0.863 | 0.774 |
| GraphSAGE + pair features | 0.885 | 0.804 |
| **Ensemble (submitted)** | 0.884 | 0.802 |

- The submitted file scored **0.79492** on the public Kaggle leaderboard.
- The ensemble averages LightGBM, logistic regression, random forest and the GNN.
- Accuracy changes by about 0.01 to 0.02 between splits, so all models except the plain GNN
  are practically equal.
- The graph features carry almost all the signal. The keywords alone are close to guessing.

## Folder structure

```
code/          all scripts (see below)
report/        report.pdf, its LaTeX source report.tex, and the figures
results/       tables written by the experiments
submissions/   submission_final.csv, the file uploaded to Kaggle
data/          the Kaggle files go here (not in this repository)
```

## How to run

You need Python 3.11 or newer (we used 3.13) and about 16 GB of memory. No GPU is needed.

1. Download the data from the
   [competition page](https://www.kaggle.com/competitions/asds-gnn-link-prediction-task/data)
   and put `node_information.csv`, `train.txt` and `test.txt` in a folder named `data`.
2. Install the packages:
   ```
   pip install -r code/requirements.txt
   ```
3. Run everything (about 20 minutes on 4 CPU cores):
   ```
   bash code/run_all.sh data
   ```

This writes `submissions/submission_final.csv` again, together with the tables in `results/`
and the figures. All random seeds are fixed.

## The code

| File | What it does |
|---|---|
| `common.py` | loads the data, hides links, computes the 38 features |
| `build_tables.py` | makes the 16 validation splits and the final training table |
| `experiments.py` | tests the feature groups, tunes the models and compares them |
| `gnn.py` | the GCN and GraphSAGE networks |
| `final.py` | trains the chosen ensemble and writes the Kaggle file |
| `extra_experiments.py` | more training data, and a GNN that also uses the pair features |
| `make_numbers.py` | collects the result numbers for the report |
| `plot_figures.py` | draws the figures |

## Method in short

If a known link stays in the graph while its features are computed, the features give away
the answer. So we hide some links first, compute the features on the remaining graph, and
learn from the hidden links. The given graph is connected, so we only hide links that keep it
connected. Feature, parameter and ensemble choices use splits 1-8, and the results above use
splits 9-16. In the code the splits are numbered from 0, so these are 0-7 and 8-15.
