import numpy as np
import c15_dist as D

def tilt(P, z, beta):
    T = P * np.exp(beta * z[:, None] * np.log1p(D.MID)[None, :]); return T / T.sum(1, keepdims=True)

def logscore(P, y):
    j = D.cell_of(y); return -np.log(np.maximum(P[np.arange(len(y)), j] / D.WID[j], 1e-300))

def cv_tilt(P, y, f, folds=5, seed=0):
    grid = np.round(np.arange(-0.6, 0.6001, 0.01), 3)
    fold = np.random.RandomState(seed).randint(0, folds, len(y)); Pn = np.zeros_like(P); betas = []
    for k in range(folds):
        tr, te = fold != k, fold == k
        mu, sd = f[tr].mean(), f[tr].std() + 1e-12; ztr, zte = (f[tr] - mu) / sd, (f[te] - mu) / sd
        ls = [logscore(tilt(P[tr], ztr, b), y[tr]).mean() for b in grid]
        b = grid[int(np.argmin(ls))]; betas.append(float(b)); Pn[te] = tilt(P[te], zte, b)
    return Pn, betas

