"""Model features, shared by train.py and predict.py so both build them the same way."""
import glob
import os

import numpy as np
import pandas as pd

FEATURES = [
    'l_ivix',       # log India VIX at the last close
    'l_xs_iv',      # average log implied daily vol of the 50 stocks
    'z_gap',        # |expected opening gap| in units of the stock's implied daily vol
    'l_rv_rel',     # stock's recent realised max moves vs the other stocks (log ratio)
    'iv_trend',     # log(vix / vix_3m)
    'res_fresh',    # results came out after the last close
    'res_today_x',  # results meeting today x share of past releases made during market hours
    'res_prevday',  # results came out during the previous session
]


def read_info(folder):
    files = sorted(glob.glob(os.path.join(folder, '*_n50.info.csv')))
    return pd.concat([pd.read_csv(f, dtype={'date': str, 'name': str, 'vix_asof': str}) for f in files],
                     ignore_index=True)


def make_features(info, user):
    """One row per (date, name) of the info rows. Blank vix columns (training files that follow a test
    day, or a stock with no quotes that day) fall back to the last value seen for the stock."""
    df = info.sort_values(['name', 'date']).copy()
    for c in ('vix', 'vix_3m'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
        df[c] = df.groupby('name')[c].ffill()
    df = df.merge(user, on=['date', 'name'], how='left')

    iv = df.vix / 100 / np.sqrt(252)
    l_iv = np.log(iv)
    df['l_ivix'] = np.log(df.ivix)
    df['l_xs_iv'] = l_iv.groupby(df.date).transform('mean')
    df['z_gap'] = (df.gap_beta * df.pred_gap - df.div_yld).abs() / iv
    l_rv = np.log(df.rv30)
    df['l_rv_rel'] = l_rv - l_rv.groupby(df.date).transform('mean')
    df['iv_trend'] = np.log(df.vix / df.vix_3m)
    df['res_today_x'] = df.res_today * df.res_habit
    return df


def predict_proba(df, model):
    mean, scale = np.array(model['mean']), np.array(model['scale'])
    X = df[model['features']].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(pd.Series(mean, index=model['features']))   # missing input -> training average
    z = (X.values - mean) / scale
    return 1 / (1 + np.exp(-(model['intercept'] + z @ np.array(model['coef']))))
