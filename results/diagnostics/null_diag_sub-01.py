"""Diagnostic (not part of the pipeline): permutation null for sub-01 scalp with labels shuffled within session vs across all trials. Reads cache/sub-01.npz only."""
import importlib.util, sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
spec = importlib.util.spec_from_file_location("train", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "train.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
z, meta, info = T.load_cache("01")
valid, main, _ = T.select_trials(meta)
ix = np.where(main)[0]
y = meta.SetSize.to_numpy().astype(int)[ix]; g = meta.session.to_numpy()[ix]
ids = (meta.session + "_" + meta.nTrial.astype(str)).to_numpy()[ix]
X = z["P_scalp"].reshape(len(meta), -1)[ix]
scheme, splits = T.outer_splits(y, g, ids, 4)
print("class counts per session (main trials):")
print(pd.crosstab(g, y))
def one(seed, mode):
    rng = np.random.default_rng(seed); yp = y.copy()
    if mode == "global":
        yp = y[rng.permutation(len(y))]
    else:
        for s in np.unique(g):
            i = np.where(g == s)[0]; yp[i] = y[i][rng.permutation(len(i))]
    pred, _, _ = T.nested_cv(X, yp, g, splits, scheme)
    # analytic E[BA | predictions] under within-session relabelling, for the within mode
    return balanced_accuracy_score(yp, pred)
for mode in ("within-session (as in pilot)", "global (diagnostic)"):
    m = "global" if mode.startswith("global") else "within"
    null = np.array(Parallel(n_jobs=-1)(delayed(one)(T.SEED * 1000 + i, m) for i in range(200)))
    print(f"{mode:30s}: null mean {null.mean():.4f}  SD {null.std():.4f}  SEM {null.std()/np.sqrt(len(null)):.4f}  95th {np.percentile(null,95):.3f}")
