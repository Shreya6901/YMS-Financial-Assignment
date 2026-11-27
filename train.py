#!/usr/bin/env python3
"""Fit the model on the training dates (data/historical_info + data/train_labels.csv) and write model.json.

  python train.py              # fit and write model.json
  python train.py --validate   # also print the date-grouped CV and the cut-off study

Nothing under evaluator/ is read: the test dates are not used for fitting, selection or the cut-off.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features import FEATURES, make_features, predict_proba, read_info

CUTOFF = 0.60   # see NOTES.md and the cut-off study below


def score(p, r):
    return np.sqrt(1 / (0.75 / p + 0.25 / r)) if p > 0 and r > 0 else 0.0


def load():
    info = read_info('data/historical_info')
    user = pd.read_csv('user_historical_info.csv', dtype={'date': str})
    lab = pd.read_csv('data/train_labels.csv', dtype={'date': str})
    df = make_features(info, user).merge(lab[['date', 'name', 'moved']], on=['date', 'name'])
    df['y'] = df.moved.astype(str).str.lower().eq('true').astype(int)
    # the README template rule on the raw info rows, only used to see how "calm" a held-out draw is
    raw = info[['date', 'name', 'vix']].rename(columns={'vix': 'vix_raw'})
    df = df.merge(raw, on=['date', 'name'])
    prev_range = (df.phi - df.plo) / df.pclose
    df['template'] = ((prev_range > 0.03) | (df.vix_raw / 100 / np.sqrt(252) > 0.02)).fillna(False).astype(bool)
    return df.reset_index(drop=True)


def fit(X, y):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X), y)
    return sc, lr


def prf(y, flag):
    tp = (flag & (y == 1)).sum()
    p = tp / flag.sum() if flag.sum() else 0.0
    r = tp / (y == 1).sum()
    return p, r, score(p, r)


def grouped_cv(df, k=5, reps=10, cuts=(0.5, 0.55, 0.6, 0.65)):
    X, y, dates = df[FEATURES].values, df.y.values, np.array(sorted(df.date.unique()))
    rows = []
    for rep in range(reps):
        p = np.zeros(len(df))
        for fold in np.array_split(np.random.RandomState(rep).permutation(dates), k):
            te = df.date.isin(fold).values
            sc, lr = fit(X[~te], y[~te])
            p[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        row = dict(logloss=log_loss(y, p), auc=roc_auc_score(y, p))
        for c in cuts:
            row['P@%.2f' % c], row['R@%.2f' % c], row['S@%.2f' % c] = prf(y, p > c)
        rows.append(row)
    print('date-grouped %d-fold CV, %d repeats (mean):' % (k, reps))
    print(pd.DataFrame(rows).mean().round(4).to_string())


def cutoff_study(df, n_sim=2000, n_test=41, cuts=np.round(np.arange(0.50, 0.67, 0.02), 2)):
    """Hold out a random 41 training dates (the size of the test set), fit on the rest, score every
    cut-off on the held-out dates. A draw with precision <= 0.60 scores 0."""
    X, y, dates, tpl = df[FEATURES].values, df.y.values, np.array(sorted(df.date.unique())), df.template.values
    rng, rows = np.random.RandomState(42), []
    for s in range(n_sim):
        te = df.date.isin(rng.choice(dates, n_test, replace=False)).values
        sc, lr = fit(X[~te], y[~te])
        p = lr.predict_proba(sc.transform(X[te]))[:, 1]
        calm = y[~te].mean() - y[te].mean()
        tpl_drop = prf(y[~te], tpl[~te])[0] - prf(y[te], tpl[te])[0]
        for c in cuts:
            P, R, S = prf(y[te], p > c)
            rows.append((s, c, calm, tpl_drop, P, R, S * (P > 0.60)))
    D = pd.DataFrame(rows, columns=['sim', 'cut', 'calm', 'tpl_drop', 'P', 'R', 'S'])
    for name, sub in (('all draws', D), ('held-out days >= 5 pts calmer', D[D.calm >= 0.05]),
                      ('calmer and template precision -7 pts', D[(D.calm >= 0.05) & (D.tpl_drop >= 0.07)])):
        g = sub.groupby('cut').agg(precision=('P', 'mean'), recall=('R', 'mean'),
                                   fail=('P', lambda s: (s <= 0.60).mean()), exp_score=('S', 'mean'))
        print('\n%s (%d draws):' % (name, sub.sim.nunique()))
        print(g.round(3).T.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--out', default='model.json')
    a = ap.parse_args()

    df = load()
    print('training rows %d, dates %d, move rate %.3f' % (len(df), df.date.nunique(), df.y.mean()))
    if a.validate:
        grouped_cv(df)
        cutoff_study(df)

    sc, lr = fit(df[FEATURES].values, df.y.values)
    model = dict(features=FEATURES, mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                 coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]), cutoff=CUTOFF,
                 trained_on='%d training dates %s..%s' % (df.date.nunique(), df.date.min(), df.date.max()))
    with open(a.out, 'w') as f:
        json.dump(model, f, indent=1)
    p = predict_proba(df, model)
    P, R, S = prf(df.y.values, p > CUTOFF)
    print('\ncoefficients (standardised):')
    for k, v in zip(FEATURES, lr.coef_[0]):
        print('  %-12s %+.3f' % (k, v))
    print('in-sample at cutoff %.2f: precision %.3f recall %.3f score %.3f  -> wrote %s' % (CUTOFF, P, R, S, a.out))


if __name__ == '__main__':
    main()
