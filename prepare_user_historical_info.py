#!/usr/bin/env python3
"""Build user_historical_info.csv: the extra (date, name) data predict.py uses.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

Sources (public, downloaded once and cached as csv under --cache):
  Yahoo Finance  daily bars for the 50 stocks, NIFTY 50 and India VIX; hourly bars for S&P 500 and
                 Nasdaq futures, WTI crude, USD/INR, Nikkei 225, Hang Seng and KOSPI
  NSE            board meeting intimations and corporate announcements (results dates, release times)

Every value on a row dated D is known before 09:15 IST on D. P below is the NSE session before D.
  ivix            India VIX close on P
  es_on, nq_on,   log move of S&P / Nasdaq futures, crude and USD/INR from 15:30 IST on P to 08:30 IST
  cl_on, inr_on   on D (last hourly bar that has closed by 08:30)
  nk_am, hs_am,   Nikkei / Hang Seng / KOSPI from their previous close to 08:30 IST on D (0 if shut on D)
  ks_am
  pred_gap        NIFTY opening gap predicted from the seven moves above. Linear fit on the sessions
                  before the first assignment date (Dec 2024 .. Feb 2026), clipped to +-3%
  gap_beta        the stock's opening gap regressed on the NIFTY opening gap, same pre-period
  rv30            EWMA (30 session half-life) of the stock's daily max move |high/low vs previous close|,
                  up to P
  div_yld         dividend / close on P when D is the ex-date (announced weeks ahead), else 0
  res_fresh       results released after the close on P (or on a holiday) and before 09:15 on D
  res_today       results board meeting scheduled for D, intimated before D, nothing released yet
  res_habit       share of the company's last 4 releases that came out during market hours
  res_prevday     results came out during P's session
"""
import argparse
import datetime as dt
import os
import re
import time

import numpy as np
import pandas as pd
import requests

UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
                    'Chrome/120.0 Safari/537.36'}
START, END = '2024-12-15', '2026-11-01'
OVERNIGHT = {'es_on': 'ES=F', 'nq_on': 'NQ=F', 'cl_on': 'CL=F', 'inr_on': 'INR=X'}
ASIA = {'nk_am': '^N225', 'hs_am': '^HSI', 'ks_am': '^KS11'}
CACHE = 'raw'


def cache_path(name):
    return os.path.join(CACHE, re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_') + '.csv')


def yahoo(sym, interval='1d'):
    """Bars from the Yahoo chart API. Daily bars are indexed by local date (YYYYMMDD), hourly bars by
    the UTC start time of the bar. Daily prices are split adjusted but not dividend adjusted."""
    bars, divs = cache_path('%s_%s' % (sym, interval)), cache_path('%s_div' % sym)
    if not os.path.exists(bars):
        t0 = int(dt.datetime.fromisoformat(START).replace(tzinfo=dt.timezone.utc).timestamp())
        t1 = int(dt.datetime.fromisoformat(END).replace(tzinfo=dt.timezone.utc).timestamp())
        for attempt in range(5):
            try:
                r = requests.get('https://query1.finance.yahoo.com/v8/finance/chart/' + requests.utils.quote(sym),
                                 params=dict(period1=t0, period2=t1, interval=interval, events='div,split'), headers=UA, timeout=30)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        r.raise_for_status()
        res = r.json()['chart']['result'][0]
        q, off = res['indicators']['quote'][0], res['meta']['gmtoffset']
        df = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close')})
        if interval == '1d':
            df['t'] = [dt.datetime.fromtimestamp(t + off, dt.timezone.utc).strftime('%Y%m%d') for t in res['timestamp']]
        else:
            df['t'] = pd.to_datetime(res['timestamp'], unit='s', utc=True)
        df.dropna(subset=['close']).drop_duplicates('t', keep='last').to_csv(bars, index=False)
        ev = (res.get('events') or {}).get('dividends') or {}
        pd.DataFrame([(dt.datetime.fromtimestamp(int(v['date']) + off, dt.timezone.utc).strftime('%Y%m%d'), v['amount'])
                      for v in ev.values()], columns=['t', 'amount']).to_csv(divs, index=False)
        time.sleep(0.3)
    df = pd.read_csv(bars, dtype={'t': str})
    if interval == '1h':
        df['t'] = pd.to_datetime(df['t'], utc=True)
    return df.set_index('t').sort_index()


def dividends(sym):
    """Cash dividends by ex-date (comes with the daily download)."""
    yahoo(sym)
    return pd.read_csv(cache_path('%s_div' % sym), dtype={'t': str}).groupby('t').amount.sum()


NSE = requests.Session()
NSE.headers.update(dict(UA, Accept='application/json', Referer='https://www.nseindia.com/'))


def nse(what, symbol, frm, to):
    path = cache_path('nse_%s_%s_%s' % (what, symbol, frm))
    if not os.path.exists(path):
        api = 'corporate-board-meetings' if what == 'bm' else 'corporate-announcements'
        for attempt in range(5):
            try:
                r = NSE.get('https://www.nseindia.com/api/' + api, timeout=60,
                            params=dict(index='equities', symbol=symbol, from_date=frm, to_date=to))
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        j = r.json()
        j = j if isinstance(j, list) else j.get('data', [])
        cols = ['bm_symbol', 'bm_date', 'bm_purpose', 'bm_desc', 'bm_timestamp'] if what == 'bm' else \
               ['symbol', 'desc', 'an_dt', 'attchmntText']
        pd.DataFrame(j, columns=cols).to_csv(path, index=False)
        time.sleep(0.6)
    return pd.read_csv(path, dtype=str).fillna('')


def utc(d, hour):
    return pd.Timestamp(d[:4] + '-' + d[4:6] + '-' + d[6:], tz='UTC') + pd.Timedelta(hours=hour)


def close_by(h, t):
    """Close of the last hourly bar that has finished by time t (bars are stamped with their start)."""
    i = h.index.searchsorted(t - pd.Timedelta(hours=1), side='right') - 1
    return h['close'].iloc[i] if i >= 0 else np.nan


def results_calendar(names, tdays):
    """One row per results board meeting: when it was intimated, when the results came out and the
    session the market could first react in."""
    tset = set(tdays)
    meet, ann = [], []
    for n in names:
        for frm, to in (('01-01-2025', '31-12-2025'), ('01-01-2026', '26-11-2026')):
            meet.append(nse('bm', n, frm, to))
        for frm, to in (('01-01-2025', '30-04-2025'), ('01-05-2025', '31-08-2025'), ('01-09-2025', '31-12-2025'),
                        ('01-01-2026', '30-04-2026'), ('01-05-2026', '31-08-2026'), ('01-09-2026', '26-11-2026')):
            ann.append(nse('an', n, frm, to))
    m = pd.concat(meet)
    m = m[(m.bm_purpose + ' ' + m.bm_desc).str.contains(r'financial\s+result', case=False)]
    m = pd.DataFrame(dict(name=m.bm_symbol, mdate=pd.to_datetime(m.bm_date, format='%d-%b-%Y').dt.strftime('%Y%m%d'),
                          told=pd.to_datetime(m.bm_timestamp, format='%d-%b-%Y %H:%M:%S')))
    m = m.groupby(['name', 'mdate']).told.min().reset_index()
    a = pd.concat(ann).drop_duplicates()
    a = a[a.desc.str.contains('Outcome of Board Meeting|Financial Result|Integrated Filing', case=False) |
          a.attchmntText.str.contains('financial result', case=False)]
    a = pd.DataFrame(dict(name=a.symbol, ts=pd.to_datetime(a.an_dt, format='%d-%b-%Y %H:%M:%S')))

    def released(r):
        # first results filing from the meeting day (late meetings can file just after midnight)
        t0 = pd.Timestamp(r['mdate'])
        x = a[(a['name'] == r['name']) & (a.ts >= t0) & (a.ts < t0 + pd.Timedelta(hours=33))].ts
        return x.min() if len(x) else pd.NaT

    def reaction(t):
        if pd.isna(t):
            return None, None
        d, hm = t.strftime('%Y%m%d'), t.hour + t.minute / 60
        if d in tset and 9.25 <= hm <= 15.5:
            return d, 'intraday'
        nxt = [x for x in tdays if x > d or (x == d and hm < 9.25)]
        return (nxt[0] if nxt else '99999999'), 'overnight'

    m['release'] = m.apply(released, axis=1)
    m['react'], m['kind'] = zip(*m.release.map(reaction))
    return m.sort_values(['name', 'mdate']).reset_index(drop=True)


def main():
    global CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    ap.add_argument('--cache', default='raw', help='folder for the downloaded data (csv)')
    a = ap.parse_args()
    CACHE = a.cache
    os.makedirs(CACHE, exist_ok=True)
    dates = open(a.dates).read().split()
    names = open(a.names).read().split()

    nifty = yahoo('^NSEI')
    tdays = list(nifty.index)
    prev = dict(zip(tdays[1:], tdays[:-1]))
    days = [d for d in tdays if d >= '20241218' and d <= dates[-1]]   # first sessions with hourly data before them

    # overnight moves for every session, so the gap model can be fitted on the pre-period
    on = pd.DataFrame(index=days)
    for col, sym in OVERNIGHT.items():
        h = yahoo(sym, '1h')
        on[col] = [np.log(close_by(h, utc(d, 3)) / close_by(h, utc(prev[d], 10))) for d in days]
    for col, sym in ASIA.items():
        h = yahoo(sym, '1h')
        vals = []
        for d in days:
            today = h[(h.index >= utc(d, 0)) & (h.index <= utc(d, 2))]
            before = h[h.index < utc(d, 0)]
            vals.append(np.log(today['close'].iloc[-1] / before['close'].iloc[-1]) if len(today) and len(before) else 0.0)
        on[col] = vals
    xcols = list(OVERNIGHT) + list(ASIA)
    # opening gaps are only looked at before the first assignment date, to fit the gap model
    pre = on[on.index < dates[0]].copy()
    pre['nifty_gap'] = [np.log(nifty.open[d] / nifty.close[prev[d]]) for d in pre.index]
    pre = pre.dropna()
    X = np.column_stack([np.ones(len(pre)), pre[xcols].values])
    coef = np.linalg.lstsq(X, pre.nifty_gap.values, rcond=None)[0]
    fitted = X @ coef
    print('gap model on %d sessions %s..%s: R2 %.3f' % (len(pre), pre.index[0], pre.index[-1],
                                                        1 - np.var(pre.nifty_gap - fitted) / np.var(pre.nifty_gap)))
    on['pred_gap'] = (coef[0] + on[xcols].fillna(0).values @ coef[1:]).clip(-0.03, 0.03)

    ivix = yahoo('^INDIAVIX').close
    day = pd.DataFrame(index=dates)
    day['ivix'] = [ivix.get(prev[d]) for d in dates]
    day = day.join(on[xcols + ['pred_gap']])

    stock = {}
    for n in names:
        s = yahoo(n + '.NS').reindex(tdays)
        pc = s.close.shift(1)
        mv = np.maximum(s.high - pc, pc - s.low) / pc
        rv30 = mv.ewm(halflife=30, min_periods=5).mean()
        g = np.log(s.open / pc).reindex(pre.index)
        ok = g.notna() & (g.abs() < 0.15)
        beta = np.cov(g[ok], pre.nifty_gap[ok])[0, 1] / np.var(pre.nifty_gap[ok], ddof=1)
        stock[n] = dict(rv30=rv30, beta=beta, div=dividends(n + '.NS'), close=s.close)

    cal = results_calendar(names, tdays)

    rows = []
    for d in dates:
        p = prev[d]
        open_d = pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=15)
        for n in names:
            st = stock[n]
            e = cal[cal['name'] == n]
            known = e[e.told < open_d]
            out_before_open = known.release < open_d
            past = e[e.release < open_d - pd.Timedelta(days=1)].tail(4)
            rows.append(dict(
                date=d, name=n, **day.loc[d].to_dict(),
                gap_beta=st['beta'], rv30=st['rv30'].get(p),
                div_yld=st['div'].get(d, 0.0) / st['close'].get(p),
                res_fresh=int(((known.react == d) & (known.kind == 'overnight') & out_before_open).any()),
                res_today=int(((known.mdate == d) & ~out_before_open).any()),
                res_habit=(past.kind == 'intraday').mean() if len(past) else 0.5,
                res_prevday=int(((known.react == p) & (known.kind == 'intraday')).any())))
    out = pd.DataFrame(rows)
    num = out.columns.drop(['date', 'name'])
    out[num] = out[num].astype(float).round(6)
    out.to_csv(a.out, index=False)
    print('wrote %s: %d dates x %d names, %d columns' % (a.out, len(dates), len(names), out.shape[1]))


if __name__ == '__main__':
    main()
