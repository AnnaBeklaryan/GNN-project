"""Step 1: build and cache the feature tables used by every experiment.

* 16 validation splits (0-7 for tuning, 8-15 for reporting). Each holds out 330 links + 330 non-links from supervised training.
  The training rows of a split come from hiding links again inside the REMAINING graph.
* final tables: training rows from the full graph, and the test rows.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys
from multiprocessing import Pool
from common import *

DATA, OUT = sys.argv[1], sys.argv[2]
N_OUTER, K, ROUNDS, FINAL_ROUNDS = 16, 330, 6, 12


def job(s):
    X, pos, neg, test = load(DATA); n = len(X); text = TextStats(X)
    rng = np.random.default_rng(1000 + s)
    if s < N_OUTER:
        kept, hid = hide_edges(pos, n, K, rng)
        p = rng.permutation(len(neg)); vneg, tneg = neg[p[:K]], neg[p[K:]]
        val = np.vstack([hid, vneg]); yv = np.r_[np.ones(K), np.zeros(K)]
        Fv = GraphFeatures(adjacency(kept, n), text)(val)
        F, y = training_table(kept, tneg, n, text, rng, ROUNDS, K)
        np.savez(f"{OUT}/split{s}.npz", F=F, y=y, Fv=Fv, yv=yv, kept=kept, tneg=tneg, val=val)
    elif s < N_OUTER + 4:                       # final training rows, in 4 parallel parts
        F, y = training_table(pos, neg, n, text, rng, FINAL_ROUNDS // 4, K)
        np.savez(f"{OUT}/final{s - N_OUTER}.npz", F=F, y=y)
    else:
        np.save(f"{OUT}/test.npy", GraphFeatures(adjacency(pos, n), text)(test))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with Pool(4) as p:
        p.map(job, range(N_OUTER + 5), chunksize=1)
