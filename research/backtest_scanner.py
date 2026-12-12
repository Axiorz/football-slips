"""Backtest of the live scanner's rule on past matches.

There is no archive of Stevenhills prices, so each ordinary bookmaker in the football-data.co.uk files stands in for it in turn.
Rule, exactly as in engine/monitor.py: fair price = 60% sharp price (Pinnacle, or Betfair Exchange where Pinnacle is missing)
+ 40% median of the other bookmakers, margins removed with the power method; bet when the stand-in bookmaker's price is at
least 3% above fair, odds 1.25-5.00. Prices are the pre-match snapshot (collected a day or more before kick-off), so the fair
price and the bet price are from the same moment. Scored on flat-stake return and on the closing fair price.
Usage: python research/backtest_scanner.py"""
import glob, json, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data")
TOP = {"E0", "D1", "I1", "SP1", "F1"}; SECOND = {"E1", "D2", "I2", "SP2", "F2"}
SOFT = ["B365", "BW", "IW", "WH", "VC", "LB", "BF", "BFD", "BV", "BMGM", "CL", "1XB", "SKB", "PP"]      # ordinary bookmakers found in the files
rng = np.random.default_rng(3)

def power3(o):
    q = 1 / o; lo = np.full(len(o), 0.5); hi = np.full(len(o), 3.0)
    for _ in range(40):
        k = (lo + hi) / 2; s = (q ** k[:, None]).sum(1); lo = np.where(s > 1, k, lo); hi = np.where(s > 1, hi, k)
    return q ** k[:, None]
def odds3(df, pre):
    cols = [pre + x for x in "HDA"]
    if not all(c in df.columns for c in cols): return None
    a = df[cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
    bad = np.isnan(a).any(1) | (a <= 1.01).any(1)
    over = np.where(bad, np.nan, (1 / np.where(bad[:, None], 2.0, a)).sum(1))
    a[bad | (over < 0.97) | (over > 1.16)] = np.nan
    return a
def ci(x, n=800):
    x = np.asarray(x, float)
    if len(x) < 20: return [float("nan")] * 2
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]; return [float(np.percentile(b, 2.5)) * 100, float(np.percentile(b, 97.5)) * 100]

rows = []
for f in sorted(glob.glob(os.path.join(D, "*.csv"))):
    season = os.path.basename(f)[:4]
    try: df = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    except Exception: continue
    df.columns = [str(c).strip().replace("﻿", "").replace("ï»¿", "") for c in df.columns]
    if "FTHG" not in df.columns: continue
    hg = pd.to_numeric(df["FTHG"], errors="coerce").values; ag = pd.to_numeric(df["FTAG"], errors="coerce").values
    ok = ~np.isnan(hg) & ~np.isnan(ag); y = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    sharp = odds3(df, "PS"); sharp_c = odds3(df, "PSC"); ex = odds3(df, "BFE"); ex_c = odds3(df, "BFEC")
    if sharp is None and ex is None: continue
    n = len(df); S = np.full((n, 3), np.nan); SC = np.full((n, 3), np.nan)
    for src, dst in ((ex, S), (sharp, S), (ex_c, SC), (sharp_c, SC)):          # Pinnacle preferred, exchange as fallback
        if src is not None:
            m = ~np.isnan(src).any(1)
            if m.any(): dst[m] = power3(src[m])
    books = {b: odds3(df, b) for b in SOFT}; books = {b: v for b, v in books.items() if v is not None and (~np.isnan(v).any(1)).sum() > 20}
    fairs = {b: np.full((n, 3), np.nan) for b in books}
    for b, v in books.items():
        m = ~np.isnan(v).any(1); fairs[b][m] = power3(v[m])
    for b, v in books.items():
        others = np.stack([fairs[o] for o in books if o != b]) if len(books) > 1 else None
        if others is None: continue
        cnt = (~np.isnan(others).any(2)).sum(0); med = np.nanmedian(others, axis=0); med = med / np.nansum(med, 1, keepdims=True)
        use = ok & ~np.isnan(v).any(1) & ~np.isnan(S).any(1) & (cnt >= 3) & (np.abs(S - med).max(1) < 0.04)
        fair = 0.6 * S + 0.4 * med; fair = fair / fair.sum(1, keepdims=True)
        edge = fair * v - 1
        for i in np.where(use)[0]:
            j = int(np.argmax(edge[i]))
            rows.append((season, df["Div"].iloc[i], b, float(v[i, j]), float(edge[i, j]), int(y[i] == j), float(v[i, j] * SC[i, j] - 1) if not np.isnan(SC[i]).any() else np.nan,
                         float(v[i].argmin() == j), float((1 / v[i]).sum() - 1)))
R = pd.DataFrame(rows, columns=["season", "div", "book", "odds", "edge", "won", "clv", "is_fav", "margin"])
R["ret"] = np.where(R["won"] == 1, R["odds"] - 1, -1.0)
print(f"bookmaker-match pairs examined: {len(R):,} | bookmakers: {sorted(R['book'].unique())} | seasons {R['season'].min()}-{R['season'].max()}")
def summ(d):
    return dict(bets=int(len(d)), roi_pct=round(float(d["ret"].mean() * 100), 2) if len(d) else None, roi_ci=[round(x, 1) for x in ci(d["ret"])], hit=round(float(d["won"].mean()), 3) if len(d) else None,
                avg_odds=round(float(d["odds"].mean()), 2) if len(d) else None, clv_pct=round(float(d["clv"].mean() * 100), 2) if d["clv"].notna().any() else None,
                beat_close=round(float((d["clv"] > 0).mean()), 3) if d["clv"].notna().any() else None)
band = R[(R["odds"] >= 1.25) & (R["odds"] <= 5.0)]
out = {"pairs": int(len(R)), "avg_bookmaker_margin_pct": round(float(R["margin"].mean() * 100), 2)}
out["by_threshold"] = {f"{int(t*100)}%": dict(summ(band[band["edge"] >= t]), share_of_matches_pct=round(float((band["edge"] >= t).mean() * 100), 2)) for t in (0.0, 0.02, 0.03, 0.05, 0.08)}
A = band[band["edge"] >= 0.03]
out["rule_3pct"] = {"all": summ(A), "by_book": {b: summ(g) for b, g in A.groupby("book") if len(g) >= 150},
                    "by_tier": {"top five leagues": summ(A[A["div"].isin(TOP)]), "second tiers": summ(A[A["div"].isin(SECOND)]), "other leagues": summ(A[~A["div"].isin(TOP | SECOND)])},
                    "by_season": {s: summ(g) for s, g in A.groupby("season")},
                    "by_odds": {"1.25-1.80": summ(A[A["odds"] < 1.8]), "1.80-2.60": summ(A[(A["odds"] >= 1.8) & (A["odds"] < 2.6)]), "2.60-5.00": summ(A[A["odds"] >= 2.6])}}
out["reference_no_rule"] = {"every bookmaker's favourite": summ(R[R["is_fav"] == 1].assign(ret=lambda d: d["ret"])), "random pick (best edge regardless of size)": summ(band)}
# a higher-margin stand-in, closer to Stevenhills: only the bookmaker-matches where the stand-in's own margin is 7% or more
hi = band[(band["margin"] >= 0.07)]
out["high_margin_books_only"] = {"share_with_alert_pct": round(float((hi["edge"] >= 0.03).mean() * 100), 2), "rule_3pct": summ(hi[hi["edge"] >= 0.03]), "pairs": int(len(hi))}
json.dump(out, open(os.path.join(HERE, "scanner_backtest.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
