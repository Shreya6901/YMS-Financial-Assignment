# Notes - Shreya Singh

## Idea

Whether a stock leaves the +-2% band depends mostly on how big a day the whole market is going to have.
On the training dates the share of stocks that moved goes from 8% to 94%, so most of my effort went into
the day-level part (how volatile will today be?) and the stock-level part is kept simple (which stocks are
jumpier than the others?). On top of that, results days are the one big stock-specific event, and their
dates are public well before the open.

## Extra data (`prepare_user_historical_info.py` -> `user_historical_info.csv`)

Every value on a row dated D is known before 09:15 IST on D (P = previous NSE session):

- `ivix`: India VIX close on P (Yahoo).
- Overnight moves from the Indian close (15:30 IST on P) to 08:30 IST on D: S&P 500 and Nasdaq futures,
  WTI crude, USD/INR, plus the morning session of the Nikkei, Hang Seng and KOSPI. Built from Yahoo hourly
  bars, using only bars that have closed by 08:30.
- `pred_gap`: linear regression of the NIFTY opening gap on those seven moves, fitted on Dec 2024 - Feb 2026,
  i.e. before the first assignment date (R2 0.53 in that window). The NIFTY open is only used inside that
  window. Clipped to +-3%.
- `gap_beta`: the stock's opening gap regressed on the NIFTY gap, same window.
- `rv30`: EWMA (30 session half-life) of the stock's daily max move `max(high-pc, pc-low)/pc` up to P,
  from Yahoo daily bars. I checked Yahoo against the info files first: pclose/phi/plo match exactly, apart
  from TRENT, which Yahoo adjusts for the 3:2 bonus in June (doesn't matter for ratios).
- `div_yld`: dividend / close on P when D is the ex-date. pclose is not dividend adjusted, so a 2% dividend
  is a 2% gap down before the stock has done anything. Ex-dates are fixed weeks ahead.
- Results flags from NSE board meeting intimations and corporate announcement timestamps. Only meetings
  intimated before 09:15 on D count.
  - `res_fresh`: results released after the close on P (or over a weekend/holiday) and before the open.
    87% of these rows moved in training (45 rows; overall rate 41%).
  - `res_today`: results meeting on D and nothing released yet. `res_habit` is the share of the company's
    last four releases that came out during market hours (HDFC Bank, ICICI and SBI release intraday; TCS
    and Infosys after the close). 74% moved when the company usually releases intraday, 55% otherwise.
  - `res_prevday`: results came out during P's session (76% moved the next day too).

## Model (`features.py`, `train.py` -> `model.json`, `predict.py`)

Logistic regression (sklearn, C=1, standardised inputs) on eight features. The coefficients are stored in
`model.json`, so `predict.py` only needs numpy/pandas.

| feature | definition | coef |
|---|---|---|
| `l_ivix` | log India VIX | +0.82 |
| `l_xs_iv` | mean over the 50 stocks of log(vix / 100 / sqrt(252)) | -0.32 |
| `z_gap` | abs(gap_beta x pred_gap - div_yld) / implied daily vol | +0.36 |
| `l_rv_rel` | log rv30 minus its cross-sectional mean that day | +0.49 |
| `iv_trend` | log(vix / vix_3m) | +0.26 |
| `res_fresh`, `res_today_x` (= res_today x res_habit), `res_prevday` | see above | +0.24, +0.18, +0.13 |

`l_xs_iv` is negative once India VIX is in. India VIX is the closing value, while the info-file vix is a
session average, so the difference picks up fear that built up late in the previous session.

Blank vix: on the 29 blanked training dates (and the odd missing quote) I carry the stock's last vix forward.
That makes it 2-3 sessions stale in training, but it lets me use all 97 dates. At grading time the files
are complete.

## Validation and the cut-off (training dates only)

Nothing under `evaluator/` is used by `train.py`. Features were chosen with date-grouped 5-fold CV
(folds are whole days, 10 repeats). With the final set: log-loss 0.580, AUC 0.74; at p > 0.50 precision
0.68 / recall 0.51 / score 0.79, at p > 0.60 0.76 / 0.38 / 0.78.

The README warns that the test days are calmer and that precision drops there, so I did not pick the
cut-off with the best CV score. Instead I simulated the real situation: 2000 times, hold out 41 random
training dates, fit on the other 56, and score each cut-off on the held-out dates, counting a fail
(precision <= 0.60) as 0 (`python train.py --validate`):

| cut-off | 0.54 | 0.56 | 0.58 | 0.60 | 0.62 |
|---|---|---|---|---|---|
| expected score, all draws | 0.782 | 0.781 | 0.779 | 0.774 | 0.767 |
| fail rate, all draws | 0.8% | 0.4% | 0.2% | 0% | 0% |
| expected score, held-out days >= 5 pts calmer (283 draws) | 0.726 | 0.739 | 0.745 | 0.750 | 0.744 |
| fail rate, same draws | 4.9% | 2.8% | 1.4% | 0% | 0% |
| expected score, calmer and the template loses >= 7 pts precision (129 draws) | 0.679 | 0.704 | 0.723 | 0.741 | 0.734 |

In an average draw 0.54-0.56 is slightly better, but in the calm draws 0.60 has both the best expected
score and no fails, and it only costs about 0.01 otherwise. So the rule is: flag a stock when p > 0.60.

## Results

- Training dates, `python evaluator/run_evaluation.py .` (in-sample): precision 0.774, recall 0.391, score 0.788.
- Test dates, `--data evaluator/data`, run once after the model and cut-off were fixed: precision 0.635,
  recall 0.296, score 0.703, PASS. Precision fell more than in my calm simulations, which is what the
  margin on the cut-off was for.

## Tried, didn't help

- XGBoost (depth 3, strong regularisation) on the same features: clearly worse CV log-loss (~0.60 vs ~0.58).
  With ~100 independent days, trees just fit noise in the day-level effect.
- Separate multi-factor gap models per stock (ONGC on crude, IT on Nasdaq...): overfit. ONGC's
  out-of-sample R2 went to -0.7 when crude moved 30% overnight in March.
- The seven overnight moves as separate features instead of `pred_gap`: about the same CV with more coefficients.
- Monday / F&O expiry dummies, volume ratio (pvolume / mddv_20), US VIX, NIFTY realised vol, yesterday's own
  move, the share of stocks that moved yesterday: no CV gain. Expiry looked useful, but there are only 5 expiry
  days in training, so I left it out.
- The stock's IV level relative to the others: adds nothing once the realised-move level and the IV trend are in.
- Fitting only on the non-blanked dates: about the same out-of-fold log-loss, so I kept all 97 dates.

## Reproduce

```
pip install -r requirements.txt
python prepare_user_historical_info.py     # downloads into raw/ (not committed), ~10 min
python train.py --validate                 # CV + cut-off study, writes model.json
python evaluator/run_evaluation.py .                         # training dates
python evaluator/run_evaluation.py . --data evaluator/data   # test dates
```

Yahoo only serves hourly bars for the last ~730 days, so a from-scratch run of the prepare script after
about Dec 2026 can't refit the gap model. That's why the finished `user_historical_info.csv` is committed.
