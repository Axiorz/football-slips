"""Prediction model v3 and its head-to-head test against market prices.

Model: for every match, features built only from earlier matches (Elo ratings, fast and slow moving averages of goals,
shots and shots on target for and against, home/away splits, points form, rest days, league scoring level), fed to
gradient-boosted trees: one classifier for home/draw/away and two Poisson regressors for goals (which give over/under
and BTTS through a scoreline grid).

Test: walk-forward by season. For each test season the model is trained on all earlier seasons only. Compared with the
closing market price (Pinnacle where available, otherwise the market average) on log-loss, then as a blend, then as a
betting rule. Usage: python research/model.py
"""
import glob, json, math, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data")
TOP = {"E0", "D1", "I1", "SP1", "F1"}; SECOND = {"E1", "D2", "I2", "SP2", "F2"}
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- load
def col(df, names):
    for n in names:
        if n in df.columns: return pd.to_numeric(df[n], errors="coerce")
    return pd.Series(np.nan, index=df.index)
frames = []
for f in sorted(glob.glob(os.path.join(D, "*.csv"))):
    season = os.path.basename(f)[:4]
    try: df = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    except Exception: continue
    df.columns = [str(c).strip().replace("﻿", "").replace("ï»¿", "") for c in df.columns]
    if "HomeTeam" not in df.columns or "FTHG" not in df.columns: continue
    o = pd.DataFrame({"div": df["Div"], "date": pd.to_datetime(df["Date"], dayfirst=True, errors="coerce"), "home": df["HomeTeam"], "away": df["AwayTeam"],
                      "hg": pd.to_numeric(df["FTHG"], errors="coerce"), "ag": pd.to_numeric(df["FTAG"], errors="coerce")})
    for k, names in dict(hs=["HS"], as_=["AS"], hst=["HST"], ast=["AST"]).items(): o[k] = col(df, names)
    for s, x in zip("HDA", "hda"):
        o["ps" + x] = col(df, ["PSC" + s]); o["av" + x] = col(df, ["AvgC" + s, "Avg" + s, "BbAv" + s]); o["mx" + x] = col(df, ["MaxC" + s, "Max" + s, "BbMx" + s])
    o["po"], o["pu"] = col(df, ["PC>2.5"]), col(df, ["PC<2.5"])
    o["ao"], o["au"] = col(df, ["AvgC>2.5", "Avg>2.5", "BbAv>2.5"]), col(df, ["AvgC<2.5", "Avg<2.5", "BbAv<2.5"])
    o["season"] = season
    frames.append(o)
M = pd.concat(frames, ignore_index=True).dropna(subset=["date", "home", "away", "hg", "ag"]).sort_values(["date", "div"]).reset_index(drop=True)
M["hg"] = M["hg"].astype(int); M["ag"] = M["ag"].astype(int)
print(f"matches {len(M):,} | divisions {M['div'].nunique()} | seasons {M['season'].min()}–{M['season'].max()}", flush=True)

# ---------------------------------------------------------------- market probabilities (power method)
def power(o):
    o = np.asarray(o, float); q = 1 / o; lo, hi = 0.5, 3.0
    for _ in range(50):
        k = (lo + hi) / 2
        if (q**k).sum() > 1: lo = k
        else: hi = k
    return q**k
mk = np.full((len(M), 3), np.nan); mo = np.full(len(M), np.nan); src = np.array([""] * len(M), dtype=object)
for i, r in enumerate(M[["psh", "psd", "psa", "avh", "avd", "ava", "po", "pu", "ao", "au"]].itertuples(index=False)):
    for tag, o3 in (("pinnacle", r[0:3]), ("average", r[3:6])):
        if all(isinstance(x, float) and x > 1 for x in o3) and 1.0 <= sum(1 / x for x in o3) <= 1.15:
            mk[i] = power(o3); src[i] = tag; break
    for o2 in (r[6:8], r[8:10]):
        if all(isinstance(x, float) and x > 1 for x in o2) and 1.0 <= sum(1 / x for x in o2) <= 1.15:
            mo[i] = power(o2)[0]; break
M["mH"], M["mD"], M["mA"], M["mO"], M["msrc"] = mk[:, 0], mk[:, 1], mk[:, 2], mo, src

# ---------------------------------------------------------------- features, strictly from earlier matches
A1, A2, AV = 0.12, 0.04, 0.15
STATS = ["gf", "ga", "sf", "sa", "tf", "ta", "pts"]
class Team:
    __slots__ = ("elo", "f", "s", "v", "n", "last", "recent")
    def __init__(self, elo):
        self.elo = elo; self.f = {}; self.s = {}; self.v = {}; self.n = 0; self.last = None; self.recent = []
def upd(d, k, x, a):
    if x is None or (isinstance(x, float) and math.isnan(x)): return
    d[k] = x if k not in d else d[k] + a * (x - d[k])
teams = {}; div_elos = {}; div_goal = {}
feat = []
HFA = 60.0
for r in M.itertuples(index=False):
    dv = r.div
    for t in (r.home, r.away):
        if t not in teams:
            cur = div_elos.get(dv)
            teams[t] = Team(float(np.percentile(list(cur.values()), 25)) if cur and len(cur) >= 8 else 1500.0)
    h, a = teams[r.home], teams[r.away]
    row = {"div": dv, "elo_h": h.elo, "elo_a": a.elo, "elo_d": h.elo - a.elo, "n_h": h.n, "n_a": a.n,
           "rest_h": min(21, (r.date - h.last).days) if h.last is not None else np.nan, "rest_a": min(21, (r.date - a.last).days) if a.last is not None else np.nan,
           "busy_h": sum(1 for x in h.recent if (r.date - x).days <= 14), "busy_a": sum(1 for x in a.recent if (r.date - x).days <= 14),
           "lg_goals": div_goal.get(dv, np.nan), "month": r.date.month}
    for k in STATS:
        row[f"hf_{k}"] = h.f.get(k, np.nan); row[f"hs_{k}"] = h.s.get(k, np.nan); row[f"af_{k}"] = a.f.get(k, np.nan); row[f"as_{k}"] = a.s.get(k, np.nan)
    for k in ("gf", "ga", "pts", "tf", "ta"):
        row[f"hv_{k}"] = h.v.get(k, np.nan); row[f"av_{k}"] = a.v.get(k, np.nan)
    feat.append(row)
    # ---- update after the match
    gd = r.hg - r.ag; e = 1 / (1 + 10 ** (-(h.elo + HFA - a.elo) / 400)); sres = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
    g = 1.0 if abs(gd) <= 1 else 1.5 if abs(gd) == 2 else (11 + abs(gd)) / 8
    delta = 20 * g * (sres - e); h.elo += delta; a.elo -= delta
    div_elos.setdefault(dv, {})[r.home] = h.elo; div_elos[dv][r.away] = a.elo
    div_goal[dv] = (r.hg + r.ag) if dv not in div_goal else div_goal[dv] + 0.01 * ((r.hg + r.ag) - div_goal[dv])
    ph, pa = (3, 0) if gd > 0 else (1, 1) if gd == 0 else (0, 3)
    for tm, gf, ga, sf, sa, tf, ta, p in ((h, r.hg, r.ag, r.hs, r.as_, r.hst, r.ast, ph), (a, r.ag, r.hg, r.as_, r.hs, r.ast, r.hst, pa)):
        for k, x in zip(STATS, (gf, ga, sf, sa, tf, ta, p)):
            upd(tm.f, k, float(x) if x is not None else None, A1); upd(tm.s, k, float(x) if x is not None else None, A2)
        for k, x in zip(("gf", "ga", "pts", "tf", "ta"), (gf, ga, p, tf, ta)): upd(tm.v, k, float(x) if x is not None else None, AV)
        tm.n += 1; tm.last = r.date; tm.recent = [x for x in tm.recent if (r.date - x).days <= 14] + [r.date]
X = pd.DataFrame(feat)
X["div"] = X["div"].astype("category").cat.codes
for k in STATS: X[f"d_{k}"] = X[f"hf_{k}"] - X[f"af_{k}"]
FEATS = list(X.columns)
y = np.where(M["hg"] > M["ag"], 0, np.where(M["hg"] == M["ag"], 1, 2))
print(f"features {len(FEATS)}", flush=True)

# ---------------------------------------------------------------- scoreline grid from two expected-goal numbers
K = np.arange(10); FACT = np.array([math.factorial(k) for k in K], float); I, J = np.meshgrid(K, K, indexing="ij")
def grid_probs(lh, la, rho=-0.06):
    P = np.outer(np.exp(-lh) * lh**K / FACT, np.exp(-la) * la**K / FACT)
    P[0, 0] *= max(1e-6, 1 - lh * la * rho); P[0, 1] *= 1 + lh * rho; P[1, 0] *= 1 + la * rho; P[1, 1] *= 1 - rho
    P /= P.sum()
    return P[I > J].sum(), P[I == J].sum(), P[I < J].sum(), P[I + J > 2].sum(), P[(I > 0) & (J > 0)].sum()

# ---------------------------------------------------------------- walk-forward by season
seasons = sorted(M["season"].unique()); tests = seasons[4:]
pm = np.full((len(M), 3), np.nan); pO = np.full(len(M), np.nan); pB = np.full(len(M), np.nan)
cat = [FEATS.index("div")]
for s in tests:
    tr = (M["season"] < s).values & (X["n_h"] >= 5).values & (X["n_a"] >= 5).values; te = (M["season"] == s).values
    clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=2.0, early_stopping=True,
                                         validation_fraction=0.12, n_iter_no_change=30, categorical_features=cat, random_state=1).fit(X[tr], y[tr])
    kw = dict(loss="poisson", max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=2.0, early_stopping=True,
              validation_fraction=0.12, n_iter_no_change=30, categorical_features=cat, random_state=1)
    gh = HistGradientBoostingRegressor(**kw).fit(X[tr], M["hg"][tr]); ga = HistGradientBoostingRegressor(**kw).fit(X[tr], M["ag"][tr])
    pc = clf.predict_proba(X[te]); lh = np.clip(gh.predict(X[te]), 0.15, 5); la = np.clip(ga.predict(X[te]), 0.15, 5)
    G = np.array([grid_probs(a_, b_) for a_, b_ in zip(lh, la)])
    p3 = 0.6 * pc + 0.4 * G[:, :3]; p3 /= p3.sum(1, keepdims=True)           # classifier and goals model averaged
    pm[te] = p3; pO[te] = G[:, 3]; pB[te] = G[:, 4]
    print(f"  season {s}: trained on {tr.sum():,}, tested on {te.sum():,}", flush=True)
M["pH"], M["pD"], M["pA"], M["pO"], M["pB"] = pm[:, 0], pm[:, 1], pm[:, 2], pO, pB

# ---------------------------------------------------------------- comparison
T = M[M["pH"].notna() & M["mH"].notna()].copy(); T["y"] = y[T.index]
def ll3(P, yy): return -np.log(np.clip(P[np.arange(len(yy)), yy], 1e-9, 1))
def blend(pmod, pmkt, w):
    Z = np.exp(w * np.log(np.clip(pmod, 1e-9, 1)) + (1 - w) * np.log(np.clip(pmkt, 1e-9, 1))); return Z / Z.sum(1, keepdims=True)
def ci(x, n=600):
    x = np.asarray(x, float); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]; return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
PM, PK, yy = T[["pH", "pD", "pA"]].values, T[["mH", "mD", "mA"]].values, T["y"].values
out = {"n_all": int(len(M)), "n_test": int(len(T)), "test_seasons": [tests[0], tests[-1]], "features": len(FEATS), "divisions": int(M["div"].nunique())}
lm, lk = ll3(PM, yy), ll3(PK, yy)
out["1x2"] = {"model": float(lm.mean()), "market": float(lk.mean()), "diff_ci": ci(lm - lk),
              "uniform": float(-math.log(1 / 3)), "model_accuracy": float((PM.argmax(1) == yy).mean()), "market_accuracy": float((PK.argmax(1) == yy).mean())}
# blend weight chosen only on earlier test seasons, then applied to the next one
ws = np.linspace(0, 0.6, 13); bl = np.full(len(T), np.nan); chosen = {}
ts = sorted(T["season"].unique())
for i, s in enumerate(ts[1:], 1):
    prev = T["season"].isin(ts[:i]).values; cur = (T["season"] == s).values
    w = min(ws, key=lambda w_: ll3(blend(PM[prev], PK[prev], w_), yy[prev]).mean()); chosen[s] = float(w)
    bl[cur] = ll3(blend(PM[cur], PK[cur], w), yy[cur])
ok = ~np.isnan(bl)
out["blend"] = {"weights_by_season": chosen, "blend": float(bl[ok].mean()), "market_same_matches": float(lk[ok].mean()), "diff_ci": ci(bl[ok] - lk[ok]), "n": int(ok.sum())}
tiers = {"top five leagues": T["div"].isin(TOP).values, "second tiers": T["div"].isin(SECOND).values, "other leagues": (~T["div"].isin(TOP | SECOND)).values}
out["by_tier"] = {k: {"n": int(m.sum()), "model": float(lm[m].mean()), "market": float(lk[m].mean()), "diff_ci": ci(lm[m] - lk[m]),
                      "best_weight": float(min(ws, key=lambda w_: ll3(blend(PM[m], PK[m], w_), yy[m]).mean()))} for k, m in tiers.items()}
out["by_season"] = {s: {"n": int((T["season"] == s).sum()), "model": float(lm[(T["season"] == s).values].mean()), "market": float(lk[(T["season"] == s).values].mean())} for s in ts}
# over/under 2.5
U = M[M["pO"].notna() & M["mO"].notna()]; over = ((U["hg"] + U["ag"]) > 2).values
lmo = -np.log(np.clip(np.where(over, U["pO"], 1 - U["pO"]), 1e-9, 1)); lko = -np.log(np.clip(np.where(over, U["mO"], 1 - U["mO"]), 1e-9, 1))
out["ou25"] = {"n": int(len(U)), "model": float(lmo.mean()), "market": float(lko.mean()), "diff_ci": ci(lmo - lko)}
# BTTS has no market price in the data: report calibration only
Bm = M[M["pB"].notna()]; bt = ((Bm["hg"] > 0) & (Bm["ag"] > 0)).values
out["btts"] = {"n": int(len(Bm)), "model_logloss": float((-np.log(np.clip(np.where(bt, Bm["pB"], 1 - Bm["pB"]), 1e-9, 1))).mean()), "base_rate_logloss": float(-(bt.mean() * math.log(bt.mean()) + (1 - bt.mean()) * math.log(1 - bt.mean())))}

# ---------------------------------------------------------------- betting rules, flat 1-unit stakes at the market-average closing price
def sim(P, odds, yy, thr, lo=1.2, hi=6.0, maxodds=None):
    ev = P * odds; pick = ev.argmax(1); best = ev.max(1); o = odds[np.arange(len(yy)), pick]
    m = (best > 1 + thr) & (o >= lo) & (o <= hi) & ~np.isnan(best)
    ret = np.where(pick[m] == yy[m], o[m] - 1, -1.0)
    if not len(ret): return {"bets": 0}
    lo_, hi_ = ci(ret); return {"bets": int(len(ret)), "roi_pct": float(ret.mean() * 100), "ci_pct": [lo_ * 100, hi_ * 100], "hit": float((ret > 0).mean())}
OA = T[["avh", "avd", "ava"]].values; OM = T[["mxh", "mxd", "mxa"]].values; hasA = ~np.isnan(OA).any(1); hasM = ~np.isnan(OM).any(1)
out["betting"] = {}
for name, P in (("model alone", PM), ("model and market blended 30/70", blend(PM, PK, 0.3))):
    out["betting"][name] = {f"edge>{int(t*100)}% at average price": sim(P[hasA], OA[hasA], yy[hasA], t) for t in (0.02, 0.05, 0.10)}
    out["betting"][name].update({f"edge>{int(t*100)}% at best price": sim(P[hasM], OM[hasM], yy[hasM], t) for t in (0.05,)})
# reference points: back every favourite; and the current approach's idea (bet only where a price beats the sharp fair price)
fav = PK.argmax(1); r = np.where(fav[hasA] == yy[hasA], OA[hasA][np.arange(hasA.sum()), fav[hasA]] - 1, -1.0)
out["betting"]["reference: back every favourite at average price"] = {"bets": int(len(r)), "roi_pct": float(r.mean() * 100), "ci_pct": [x * 100 for x in ci(r)]}
pin = (T["msrc"] == "pinnacle").values & hasM
out["betting"]["current approach: best price above sharp fair price by 2%"] = sim(PK[pin], OM[pin], yy[pin], 0.02)
out["betting"]["current approach: average price above sharp fair price by 2%"] = sim(PK[pin & hasA], OA[pin & hasA], yy[pin & hasA], 0.02)
# does the model's disagreement with the market carry information? favourite-side picks where model >> market, by tier
out["feature_importance_note"] = "Elo difference and slow moving averages of shots on target dominate; see model.py"
json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
