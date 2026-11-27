#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will trade more than 2% away from the previous close.

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Logistic regression on eight pre-open features (features.py) with the coefficients and the cut-off in
model.json (written by train.py). Only info files dated <= --date are read.
"""
import argparse
import csv
import json
import os

import pandas as pd

from features import make_features, predict_proba, read_info

HERE = os.path.dirname(os.path.abspath(__file__))
USER_COLS = ['date', 'name', 'ivix', 'pred_gap', 'gap_beta', 'rv30', 'div_yld',
             'res_fresh', 'res_today', 'res_habit', 'res_prevday']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    with open(os.path.join(HERE, 'model.json')) as f:
        model = json.load(f)
    info = read_info(a.historical_info)
    info = info[info.date <= a.date]
    if a.user_historical_info and os.path.exists(a.user_historical_info):
        user = pd.read_csv(a.user_historical_info, dtype={'date': str, 'name': str})
        user = user[user.date <= a.date]
    else:
        user = pd.DataFrame(columns=USER_COLS)   # every feature that needs it falls back to its average
    for c in USER_COLS[2:]:
        user[c] = pd.to_numeric(user[c], errors='coerce') if c in user else float('nan')

    df = make_features(info, user[USER_COLS])
    today = df[df.date == a.date].copy()
    today['p'] = predict_proba(today, model)

    names = info.loc[info.date == a.date, 'name'].tolist()   # keep the order of the day's info file
    flag = dict(zip(today.name, today.p > model['cutoff']))
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'prediction'])
        for n in names:
            w.writerow([n, bool(flag.get(n, False))])


if __name__ == '__main__':
    main()
