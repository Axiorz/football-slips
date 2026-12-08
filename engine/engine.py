"""Engine v2.
 1. Team strengths: Dixon-Coles style attack/defence fit per league on two seasons, time-decayed, on a goals/xG blend.
 2. Walk-forward backtest on 2026/27 against Betfair Exchange closing odds to choose the model weight (by log-loss).
 3. Sharp benchmark: exchange / market-average odds (football-data fixtures.csv) -> implied expected goals -> fair prices
    for every Stevenhills market (BTTS, O/U 3.5, double chance, DNB) from the same scoreline matrix.
 4. Power-method margin removal; 50% shrink toward the bookmaker's vig-free price; edge; tickets; Kelly.
Usage: venv/bin/python engine.py HH:MM"""
import csv, json, math, re, sys, datetime as dt, collections
import numpy as np
from scipy.optimize import minimize

import os
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); os.chdir(DATA)
MUT = dt.timezone(dt.timedelta(hours=4)); NOWDT = dt.datetime.now(MUT).replace(tzinfo=None); TODAY = NOWDT.date(); NOW = NOWDT.strftime("%H:%M")
_y = TODAY.year if TODAY.month >= 7 else TODAY.year - 1
CUR, PREV = f"{_y % 100:02d}{(_y + 1) % 100:02d}", f"{(_y - 1) % 100:02d}{_y % 100:02d}"
DIVS = {"Premier League": "E0", "La Liga": "SP1", "Serie A": "I1", "Bundesliga": "D1", "Ligue 1": "F1"}
XI, PEN, RHO = 0.0025, 0.6, -0.06
N = 9

def rd(f): return list(csv.DictReader(open(f, encoding="utf-8-sig")))
def pdate(s):
    d, m, y = s.split("/"); y = int(y) + (2000 if len(y) == 2 else 0); return dt.date(y, int(m), int(d))
def fl(x):
    try: return float(x)
    except (TypeError, ValueError): return None

def load(div):
    M = []
    for s in (PREV, CUR):
        if not os.path.exists(f"fd/{s}_{div}.csv"): continue
        for r in rd(f"fd/{s}_{div}.csv"):
            if not r.get("FTHG") or not r.get("Date"): continue
            M.append(dict(d=pdate(r["Date"]), h=r["HomeTeam"], a=r["AwayTeam"], hg=int(r["FTHG"]), ag=int(r["FTAG"]),
                          hx=fl(r.get("HxG")), ax=fl(r.get("AxG")), season=s,
                          ex=[fl(r.get(k)) for k in ("BFECH", "BFECD", "BFECA")], ou=[fl(r.get("BFEC>2.5")), fl(r.get("BFEC<2.5"))]))
    return sorted(M, key=lambda m: m["d"])

def fit(M, asof, xg_w=0.5):
    T = sorted({m["h"] for m in M} | {m["a"] for m in M}); ix = {t: i for i, t in enumerate(T)}; n = len(T)
    hi = np.array([ix[m["h"]] for m in M]); ai = np.array([ix[m["a"]] for m in M])
    yh = np.array([(1 - xg_w) * m["hg"] + xg_w * m["hx"] if m["hx"] is not None else m["hg"] for m in M], float)
    ya = np.array([(1 - xg_w) * m["ag"] + xg_w * m["ax"] if m["ax"] is not None else m["ag"] for m in M], float)
    w = np.exp(-XI * np.array([(asof - m["d"]).days for m in M], float))
    def f(p):
        c, hm, att, de = p[0], p[1], p[2:2 + n], p[2 + n:]
        lh = np.exp(c + hm + att[hi] - de[ai]); la = np.exp(c + att[ai] - de[hi])
        loss = np.sum(w * (lh - yh * np.log(lh) + la - ya * np.log(la))) + PEN * (att @ att + de @ de)
        gh, ga = w * (lh - yh), w * (la - ya)
        g = np.zeros_like(p); g[0] = gh.sum() + ga.sum(); g[1] = gh.sum()
        ga_att = np.zeros(n); ga_def = np.zeros(n)
        np.add.at(ga_att, hi, gh); np.add.at(ga_att, ai, ga); np.add.at(ga_def, ai, -gh); np.add.at(ga_def, hi, -ga)
        g[2:2 + n] = ga_att + 2 * PEN * att; g[2 + n:] = ga_def + 2 * PEN * de
        return loss, g
    p = minimize(f, np.zeros(2 + 2 * n), jac=True, method="L-BFGS-B").x
    return dict(c=p[0], home=p[1], att={t: p[2 + ix[t]] for t in T}, de={t: p[2 + n + ix[t]] for t in T})
def lam(F, h, a):
    if h not in F["att"] or a not in F["att"]: return None
    return math.exp(F["c"] + F["home"] + F["att"][h] - F["de"][a]), math.exp(F["c"] + F["att"][a] - F["de"][h])

FACT = np.array([math.factorial(k) for k in range(N + 1)], float); K = np.arange(N + 1)
def matrix(lh, la, rho=RHO):
    P = np.outer(np.exp(-lh) * lh**K / FACT, np.exp(-la) * la**K / FACT)
    P[0, 0] *= max(1e-6, 1 - lh * la * rho); P[0, 1] *= 1 + lh * rho; P[1, 0] *= 1 + la * rho; P[1, 1] *= 1 - rho
    return P / P.sum()
I, J = np.meshgrid(K, K, indexing="ij")
def markets(P):
    o = {"H": P[I > J].sum(), "D": P[I == J].sum(), "A": P[I < J].sum(), "BY": P[(I > 0) & (J > 0)].sum()}
    for n in (1, 2, 3): o[f"O{n}5"] = P[I + J > n].sum(); o[f"U{n}5"] = 1 - o[f"O{n}5"]
    o["BN"] = 1 - o["BY"]; o["1X"], o["X2"], o["12"] = o["H"] + o["D"], o["A"] + o["D"], o["H"] + o["A"]
    return {k: float(v) for k, v in o.items()}
def top_score(P):
    i, j = np.unravel_index(P.argmax(), P.shape); return f"{i}-{j}"

def power(odds, total=1.0):
    """Power-method margin removal: p_i = (1/o_i)^k with k chosen so the probabilities sum to `total`."""
    q = np.array([1 / o for o in odds]); lo, hi = 0.5, 3.0
    for _ in range(60):
        k = (lo + hi) / 2
        if (q**k).sum() > total: lo = k
        else: hi = k
    return list(q**k)
def implied_lambdas(pH, pD, pA, pO, ah=None):
    """Expected goals that reproduce a fair 1X2, over-2.5 and (half-line) Asian handicap price."""
    def f(x):
        P = matrix(math.exp(x[0]), math.exp(x[1])); m = markets(P)
        e = (m["H"] - pH)**2 + (m["D"] - pD)**2 + (m["A"] - pA)**2 + (0 if pO is None else 1.5 * (m["O25"] - pO)**2)
        if ah: e += 1.5 * (float(P[(I - J) + ah[0] > 0].sum()) - ah[1])**2
        return e
    x = minimize(f, [math.log(1.4), math.log(1.1)], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-9, maxiter=400)).x
    return math.exp(x[0]), math.exp(x[1])
def ll(p): return -math.log(max(p, 1e-9))

# ---------------- backtest ----------------
def backtest():
    rec = []
    for lg, div in DIVS.items():
        M = load(div); cur = [m for m in M if m["season"] == CUR]
        weeks = sorted({m["d"].isocalendar()[:2] for m in cur})[3:]
        for wk in weeks:
            test = [m for m in cur if m["d"].isocalendar()[:2] == wk]; asof = min(m["d"] for m in test)
            train = [m for m in M if m["d"] < asof]
            Fx, Fg = fit(train, asof, 0.5), fit(train, asof, 0.0)
            for m in test:
                if None in m["ex"] or None in m["ou"]: continue
                lx, lg_ = lam(Fx, m["h"], m["a"]), lam(Fg, m["h"], m["a"])
                if not lx or not lg_: continue
                fair = power(m["ex"]); fo = power(m["ou"])[0]
                mm = markets(matrix(*implied_lambdas(*fair, fo)))
                res = "H" if m["hg"] > m["ag"] else "D" if m["hg"] == m["ag"] else "A"
                rec.append(dict(res=res, o25=m["hg"] + m["ag"] > 2, bt=m["hg"] > 0 and m["ag"] > 0, u35=m["hg"] + m["ag"] < 4,
                                mx=markets(matrix(*lx)), mg=markets(matrix(*lg_)), mk=mm, fair=dict(zip("HDA", fair)), fo=fo))
    def score(w, key):
        s = collections.Counter()
        for r in rec:
            b = lambda k: w * r[key][k] + (1 - w) * r["mk"][k]
            s["1X2"] += ll(w * r[key][r["res"]] + (1 - w) * r["fair"][r["res"]])
            s["O/U 2.5"] += ll(b("O25") if r["o25"] else b("U25"))
            s["BTTS"] += ll(b("BY") if r["bt"] else b("BN"))
            s["U/O 3.5"] += ll(b("U35") if r["u35"] else b("O35"))
        return {k: v / len(rec) for k, v in s.items()}
    grid = [0, .1, .2, .3, .4, .5, 1.0]
    tab = {key: {w: score(w, key) for w in grid} for key in ("mx", "mg")}
    tot = lambda key, w: sum(tab[key][w].values())
    key = min(("mx", "mg"), key=lambda k: tot(k, 1.0))
    wbest = min(grid[:-1], key=lambda w: tot(key, w))
    return dict(n=len(rec), variant="goals+xG blend" if key == "mx" else "goals only", w=wbest,
                model=tab[key][1.0], market=tab[key][0], blend=tab[key][wbest],
                other_variant_total=tot("mg" if key == "mx" else "mx", 1.0), chosen_total=tot(key, 1.0), xg_w=0.5 if key == "mx" else 0.0)

BT = backtest()
W = BT["w"]
print(f"BACKTEST n={BT['n']} variant={BT['variant']} best model weight={W}")
for k in ("1X2", "O/U 2.5", "BTTS", "U/O 3.5"): print(f"  log-loss {k:8} model {BT['model'][k]:.4f}  market {BT['market'][k]:.4f}  blend {BT['blend'][k]:.4f}")

# ---------------- this week's prices: every league on Stevenhills ----------------
import difflib
def ld(f):
    d = json.load(open(f)); return json.loads(d) if isinstance(d, str) else d
SH, VP = ld("sh_all.json"), ld("vp_all.json")
DIV = {"England - Premier League": "E0", "England - Championship": "E1", "England - League One": "E2", "England - League Two": "E3", "England - National League": "EC",
       "Scotland - Premiership": "SC0", "Scotland - Championship": "SC1", "Scotland - League 1": "SC2", "Scotland - League 2": "SC3", "Germany - Bundesliga": "D1",
       "Germany - 2. Bundesliga": "D2", "Italy - Serie A": "I1", "Italy - Serie B": "I2", "Spain - LaLiga": "SP1", "Spain - LaLiga 2": "SP2", "France - Ligue 1": "F1",
       "France - Ligue 2": "F2", "Netherlands - Eredivisie": "N1", "Portugal - Liga Portugal": "P1", "Turkiye - Super Lig": "T1", "Greece - Super League": "G1"}
MAJOR = set(DIV) | {"International Clubs - UEFA Champions League", "International Clubs - UEFA Europa League", "International Clubs - UEFA Conference League"}
FD = {"Manchester City": "Man City", "Manchester United": "Man United", "Nottingham Forest": "Nott'm Forest", "Athletic Bilbao": "Ath Bilbao", "Atletico Madrid": "Ath Madrid",
      "Real Betis Seville": "Betis", "RC Celta de Vigo": "Celta", "RC Deportivo de A Coruna": "La Coruna", "Racing Santander": "Santander", "Real Sociedad San Sebastian": "Sociedad",
      "Rayo Vallecano": "Vallecano", "AC Milan": "Milan", "Eintracht Frankfurt": "Ein Frankfurt", "1. FC Cologne": "FC Koln", "Borussia Monchengladbach": "M'gladbach",
      "Paris Saint-Germain": "Paris SG", "Sheffield United": "Sheffield United", "Sheffield Wednesday": "Sheffield Weds", "West Bromwich Albion": "West Brom",
      "Queens Park Rangers": "QPR", "Wolverhampton Wanderers": "Wolves", "Sporting CP": "Sp Lisbon", "Sporting Braga": "Sp Braga", "SC Braga": "Sp Braga"}
STOP = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "us", "cd", "ud", "sd", "rc", "rcd", "sv", "vfb", "vfl", "tsg", "fsv", "bsc", "1", "07", "04", "05", "1907", "calcio", "club", "de", "the",
        "city", "town", "united", "athletic", "wanderers", "rovers", "albion", "county", "hotspur", "olympique", "stade", "real", "sporting", "sk", "fk", "as", "og", "ogc", "aj", "estac", "ss", "bc", "cfc", "hsv"}
def norm(n):
    n = FD.get(n, n).lower().replace("'", "").replace(".", " ").replace("-", " ")
    t = [w for w in n.split() if w not in STOP]
    return " ".join(t) if t else n
def sim(a, b):
    a, b = norm(a), norm(b)
    if a == b: return 1.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if a and b and (a in b or b in a or a.split()[0] == b.split()[0]): r = max(r, 0.8)
    return r
FXL = collections.defaultdict(list)
for r in rd("fd/fixtures.csv"):
    try: FXL[r["Div"]].append((pdate(r["Date"]), r))
    except Exception: pass
def find_fx(league, home, away, date):
    best, bs = None, 0
    for d, r in FXL.get(DIV.get(league, ""), []):
        if abs((d - date).days) > 1: continue
        sh_, sa_ = sim(home, r["HomeTeam"]), sim(away, r["AwayTeam"])
        if min(sh_, sa_) >= 0.55 and sh_ + sa_ > bs: best, bs = r, sh_ + sa_
    return best if bs >= 1.3 else None

def short(n):
    S = {"Manchester City": "Man City", "Manchester United": "Man United", "Paris Saint-Germain": "PSG", "Borussia Dortmund": "Dortmund", "Borussia Monchengladbach": "Gladbach",
         "Real Betis Seville": "Real Betis", "Real Sociedad San Sebastian": "Real Sociedad", "Tottenham Hotspur": "Tottenham", "Brighton & Hove Albion": "Brighton",
         "Racing Club De Lens": "Lens", "Stade Rennais FC": "Rennes", "Stade Brest 29": "Brest", "Olympique Lyon": "Lyon", "Olympique Marseille": "Marseille",
         "Juventus Turin": "Juventus", "Lazio Rome": "Lazio", "Inter Milano": "Inter", "1. FC Cologne": "Cologne", "Hamburger SV": "Hamburg", "RC Deportivo de A Coruna": "Deportivo",
         "RC Celta de Vigo": "Celta Vigo", "Hapoel Be`er Sheva FC": "Hapoel Beer Sheva", "Eintracht Frankfurt": "Frankfurt", "Bayer Leverkusen": "Leverkusen"}
    if n in S: return S[n]
    n = re.sub(r"^(FC|AFC|SSC|ACF|AS|SC|VfB|TSG|FSV|OGC|RSC|SCU|NK|GNK|KKS|PFC|SL|SK|CA|US|AJ|AC|SV 07|ESTAC) ", "", n)
    return re.sub(r" (FC|CF|AFC|Calcio|OSC|SK|BC|UD|SCO|AC|1907|07|04|Alsace|Istanbul|Rotterdam|Eindhoven|Piraeus|Glasgow|Bialystok|Budapest|Athens|Linz|Masazir|Turin|Thessaloniki)$", "", n)
def lname(l): return l.replace("International Clubs - ", "").replace("England - ", "").replace("Spain - LaLiga", "La Liga").replace("Italy - ", "").replace("Germany - ", "").replace("France - ", "") if l in MAJOR and not l.startswith("Scotland") and not l.startswith("Greece") and not l.startswith("Turkiye") and not l.startswith("Netherlands") and not l.startswith("Portugal") else l

SEL = {("CP", "H"): "H", ("CP", "D"): "D", ("CP", "A"): "A", ("DC", "HD"): "1X", ("DC", "AD"): "X2", ("DC", "HA"): "12", ("BT", "Y"): "BY", ("BT", "N"): "BN",
       ("DB", "H"): "DNBH", ("DB", "A"): "DNBA"}
MKT = {"H": "1X2", "D": "1X2", "A": "1X2", "1X": "Double Chance", "X2": "Double Chance", "12": "Double Chance", "BY": "BTTS", "BN": "BTTS", "DNBH": "Draw No Bet", "DNBA": "Draw No Bet"}
def label(k, h, a):
    L = {"H": f"{h} to win", "D": "Draw", "A": f"{a} to win", "1X": f"{h} or Draw (1X)", "X2": f"{a} or Draw (X2)", "12": "No draw (12)", "BY": "BTTS Yes", "BN": "BTTS No",
         "DNBH": f"{h} (Draw No Bet)", "DNBA": f"{a} (Draw No Bet)"}
    return L[k] if k in L else f"{'Under' if k[0]=='U' else 'Over'} {k[1]}.5 goals"
def book_prices(m):
    out = {}
    for k in m.get("markets", []):
        try: sels = [(s[0], float(s[2])) for s in k["sel"] if s[2] and float(s[2]) > 1]
        except ValueError: continue
        if len(sels) < 2: continue
        if k["code"] == "UO":
            mm = re.match(r"\+(\d)\.5", k["line"] or "")
            if not mm or len(sels) != 2 or int(mm.group(1)) not in (1, 2, 3): continue
            keys = {"U": f"U{mm.group(1)}5", "O": f"O{mm.group(1)}5"}
        elif k["code"] in ("CP", "DC", "BT", "DB"): keys = {c: SEL.get((k["code"], c)) for c, _ in sels}
        else: continue
        if k["code"] == "CP" and len(sels) != 3: continue
        fair = power([o for _, o in sels], 2.0 if k["code"] == "DC" else 1.0)
        over = (sum(1 / o for _, o in sels) / (2.0 if k["code"] == "DC" else 1.0) - 1) * 100
        for (c, o), p in zip(sels, fair):
            if keys.get(c): out[keys[c]] = dict(odds=o, fair=float(p), code=k["book"], margin=over)
    return out

BX = collections.defaultdict(list)
try:
    for x in json.load(open("bx.json")): BX[x["mut"][:10]].append(x)
except Exception: pass
def find_bx(home, away, iso, ko):
    best, bs = None, 0
    t0 = int(ko[:2]) * 60 + int(ko[3:])
    for x in BX.get(iso, []):
        t1 = int(x["mut"][11:13]) * 60 + int(x["mut"][14:16])
        if abs(t1 - t0) > 10: continue
        sh_ = max(sim(home, x["home"]), sim(home, x["hs"])); sa_ = max(sim(away, x["away"]), sim(away, x["as_"]))
        if min(sh_, sa_) >= 0.6 and sh_ + sa_ > bs: best, bs = x, sh_ + sa_
    return best if bs >= 1.4 else None
# Recent form from football-data.org (ten competitions); every team's matches across those competitions, newest first
FORM = collections.defaultdict(list); FNAMES = {}
try:
    for code, ms in json.load(open("fdo.json")).items():
        for x in ms:
            FNAMES[x["home"]] = x["hs"]; FNAMES[x["away"]] = x["as_"]
            FORM[x["home"]].append((x["date"], "H", x["hg"], x["ag"], x["as_"] or x["away"], code))
            FORM[x["away"]].append((x["date"], "A", x["ag"], x["hg"], x["hs"] or x["home"], code))
except Exception: pass
import unicodedata
FSTOP = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "us", "cd", "ud", "rc", "rcd", "sv", "vfb", "vfl", "tsg", "fsv", "1", "07", "04", "05", "1907", "calcio", "club", "clube", "de", "cfc", "hsv", "bc", "sk", "fk", "ogc", "aj"}
FORM_LEAGUES = {"England - Premier League", "England - Championship", "Spain - LaLiga", "Italy - Serie A", "Germany - Bundesliga", "France - Ligue 1", "Netherlands - Eredivisie",
                "Portugal - Liga Portugal", "International Clubs - UEFA Champions League", "International Clubs - UEFA Europa League", "International Clubs - UEFA Conference League"}
def ftok(n):
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().lower().replace("'", "").replace(".", " ").replace("-", " ").replace("munchen", "munich")
    return frozenset(w for w in n.split() if w not in FSTOP)
def fsim(a, b):
    A, B = ftok(a), ftok(b)
    if not A or not B: return 0
    if A == B: return 1.0
    small = A if len(A) < len(B) else B
    if (A <= B or B <= A) and any(len(w) >= 4 for w in small): return 0.9
    return difflib.SequenceMatcher(None, " ".join(sorted(A)), " ".join(sorted(B))).ratio() * 0.85
_fcache = {}
def form_of(team):
    if team not in _fcache:
        best, bs = None, 0
        for n, sn in FNAMES.items():
            sc = max(fsim(team, n), fsim(team, sn) if sn else 0)
            if sc > bs: best, bs = n, sc
        _fcache[team] = best if bs >= 0.9 else None
    n = _fcache[team]
    if not n: return None
    last = sorted(FORM[n], reverse=True)[:5]
    if len(last) < 3: return None
    return dict(seq="".join("W" if gf > ga else "D" if gf == ga else "L" for _, _, gf, ga, _, _ in last), gf=sum(x[2] for x in last), ga=sum(x[3] for x in last), n=len(last),
                games=[f"{'W' if gf > ga else 'D' if gf == ga else 'L'} {gf}-{ga} {'v' if ha == 'H' else 'at'} {opp}" for _, ha, gf, ga, opp, _ in last])
ADJ = {}
vp_by = {m["name"]: m for m in VP.get("matches", [])}
def hhmm_add(t, mins):
    h, m = map(int, t.split(":")); x = h * 60 + m + mins; return f"{x//60:02d}:{x%60:02d}"
CUT = NOWDT + dt.timedelta(minutes=15)
rows, VALUE, NEAR, scanned = [], [], [], 0
for m in SH["matches"]:
    mt = re.match(r"(\d\d) (\w{3}) (\d\d):(\d\d)", m.get("time") or "")
    if not mt or m.get("err") or " v " not in m["name"]: continue
    try: kd = dt.datetime.strptime(f"{mt.group(1)} {mt.group(2)} {TODAY.year} {mt.group(3)}:{mt.group(4)}", "%d %b %Y %H:%M")
    except ValueError: continue
    if kd.date() < TODAY - dt.timedelta(days=60): kd = kd.replace(year=TODAY.year + 1)
    hh = kd.hour; ko = kd.strftime("%H:%M"); betd = kd.date() - dt.timedelta(days=1 if hh < 6 else 0); bet = betd.isoformat(); skey = kd.strftime("%Y%m%d%H%M")
    if not TODAY <= betd <= TODAY + dt.timedelta(days=7) or kd <= CUT: continue
    league = m["league"]; home, away = m["name"].split(" v ", 1)
    px = book_prices(m)
    if "H" not in px: continue
    vpx = book_prices(vp_by[m["name"]]) if m["name"] in vp_by else {}
    ext = []; bench = "Stevenhills vig-free"; fair3 = [px[s]["fair"] for s in "HDA"]; fo = px["O25"]["fair"] if "O25" in px else None; ah = None
    # kick-off 00:00-03:59 MUT is the previous calendar day in Europe
    fx = find_fx(league, home, away, kd.date() - dt.timedelta(days=1 if hh < 4 else 0)) if league in DIV else None
    if fx:
        def fairs(cols, lo=0.97, hi=1.12):
            o = [fl(fx.get(c)) for c in cols]
            if None in o or min(o) <= 1 or not lo <= sum(1 / x for x in o) <= hi: return None
            return power(o)
        a3, e3 = fairs(("AvgH", "AvgD", "AvgA")), fairs(("BFEH", "BFED", "BFEA"), 0.97, 1.06)
        if a3:
            use_ex = e3 and max(abs(x - y) for x, y in zip(a3, e3)) < 0.04       # thin exchange markets carry junk prices
            cand3 = e3 if use_ex else a3
            if max(abs(x - y) for x, y in zip(cand3, fair3)) < 0.10:           # must roughly agree with the bookmaker, else it is a mismatch
                ext.append(("Betfair Exchange" if use_ex else "Market average", cand3, 3.0 if use_ex else 2.0))
                if use_ex: ext.append(("Market average", a3, 1.5))
                a2, e2 = fairs(("Avg>2.5", "Avg<2.5")), fairs(("BFE>2.5", "BFE<2.5"), 0.97, 1.06)
                if a2: fo = e2[0] if (use_ex and e2 and abs(e2[0] - a2[0]) < 0.04) else a2[0]
                line, aa = fl(fx.get("AHh")), fairs(("AvgAHH", "AvgAHA"))
                if line is not None and aa and abs(line * 2 % 2 - 1) < 1e-9: ah = (line, aa[0])
    bxm = find_bx(home, away, kd.date().isoformat(), ko)
    if bxm and 1.0 <= sum(1 / o for o in bxm["avg"]) <= 1.12:
        b3 = power(bxm["avg"])
        if max(abs(x - y) for x, y in zip(b3, fair3)) < 0.10: ext.append(("BetExplorer average", b3, 2.0))
    agree = None
    if ext:
        wsum = sum(w for _, _, w in ext); cons = [sum(w * f[i] for _, f, w in ext) / wsum for i in range(3)]; tot = sum(cons)
        agree = max((abs(a[i] - b[i]) for _, a, _ in ext for _, b, _ in ext for i in range(3)), default=0.0)
        fair3 = [c / tot for c in cons]; bench = " + ".join(dict.fromkeys(t for t, _, _ in ext))
    nb = len({t for t, _, _ in ext})
    sharp = nb > 0; major = league in MAJOR
    lmk = implied_lambdas(*fair3, fo, ah)
    raw = markets(matrix(*lmk))
    def price(k, v, pxs):
        if k.startswith("DNB"):
            s = k[-1]
            if s not in pxs or "D" not in pxs: return None
            cal = 0.5 * raw[s] + 0.5 * pxs[s]["fair"]; calD = 0.5 * raw["D"] + 0.5 * pxs["D"]["fair"]
            return raw[s], cal, (cal * v["odds"] + calD - 1) * 100, (raw[s] * v["odds"] + raw["D"] - 1) * 100
        cal = 0.5 * raw[k] + 0.5 * v["fair"]; return raw[k], cal, (cal * v["odds"] - 1) * 100, (raw[k] * v["odds"] - 1) * 100
    cands = []
    for book, pxs in (("Stevenhills", px), ("Value Plus", vpx)):
        for k, v in pxs.items():
            pr = price(k, v, pxs)
            if not pr: continue
            r_, cal, edge, redge = pr
            c = dict(k=k, book=book, pick=label(k, short(home), short(away)), market=(MKT[k] if k in MKT else f"O/U {k[1]}.5"), odds=v["odds"], code=v["code"],
                     fair=v["fair"], margin=v.get("margin"), raw=r_, cal=cal, edge=edge, raw_edge=redge, sharp_odds=1 / max(r_, 1e-6))
            if sharp:
                scanned += 1
                direct = k in ("H", "D", "A")                       # benchmarked directly; other markets are derived from expected goals
                trust = "high" if (nb >= 2 and direct) else "medium" if (nb >= 2 or direct) else "low"
                c["trust"] = trust; c["bar"] = {"high": 2.5, "medium": 4.0, "low": 6.0}[trust]
                if edge >= c["bar"] and 1.2 <= v["odds"] <= 6:
                    kq = (cal * v["odds"] - 1) / (v["odds"] - 1) if not k.startswith("DNB") else 0
                    VALUE.append(dict(c, nb=nb, day=bet, key=skey + home, kelly=max(0, min(100, int(5 * round(3000 * 0.2 * kq / 5))))))
            if sharp and 1.2 <= v["odds"] <= 6 and not k.startswith("DNB"): NEAR.append(dict(c, day=bet, key=skey + home))
            if book == "Stevenhills": cands.append(c)
    for c in cands: c["vp"] = (vpx.get(c["k"]) or {}).get("odds")
    fairs = {c["k"]: round(c["sharp_odds"], 3) for c in cands}
    # Goal markets (BTTS, over/under) are derived from expected goals, so with a single 1X2 benchmark they are not really checked:
    # on benchmarked matches allow them only when a second benchmark with a goals line exists.
    RESULT = ("H", "D", "A", "1X", "X2", "12")
    band = [c for c in cands if 1.30 <= c["odds"] <= 1.85 and c["cal"] >= 0.58 and not c["k"].startswith("DNB") and (c["k"] in RESULT or nb >= 2 or not sharp)]
    reserve = bool(re.search(r"Amateur|U1\d|U2\d|Youth|Reserve|EFL Trophy|Premier League 2| II\b| B$", league + " " + home + " | " + away))
    best = max(band, key=lambda c: c["edge"]) if band else None
    is_val = bool(best and sharp and best["edge"] >= best.get("bar", 2.5))
    for c in cands: c["k_"] = c["k"]
    tier = "C" if not best else "A" if is_val else "B" if (sharp or major) and best["edge"] >= -7 and best["cal"] >= 0.60 else "C"
    score = (best["edge"] + 15 * (best["cal"] - 0.6) + (0.5 if nb >= 2 else 0 if sharp else -0.5 if major else -2.0)) if best else -99
    rows.append(dict(reserve=reserve, form=({"home": form_of(home), "away": form_of(away)} if FORM and league in FORM_LEAGUES else None), fairs=fairs, mid=int(m["id"]), iso=kd.date().isoformat(), nb=nb, agree=agree, day=bet, date=kd.strftime("%d %b"), ko=ko, sortkey=skey, key=skey + home, league=lname(league), home=short(home), away=short(away),
                     code=px["H"]["code"], proj=top_score(matrix(*lmk)), p1x2={s: 0.5 * raw[s] + 0.5 * px[s]["fair"] for s in "HDA"}, best=best, tier=tier, score=score,
                     basis=f"Benchmark: {bench}" + (" with Asian handicap" if ah else "") + f". Market implies {lmk[0]:.2f}–{lmk[1]:.2f} goals.", note="", bench=bench, sharp=sharp, major=major,
                     has_model=False, odds1x2=[px[s]["odds"] for s in "HDA"], xg=[round(lmk[0], 2), round(lmk[1], 2)], value=[]))

def kelly(to, cp): return (to * cp - 1) / (to - 1)
def r5(x): return int(5 * round(x / 5))
def build(L, bonus=.15):
    to = math.prod(r["best"]["odds"] for r in L); cp = math.prod(r["best"]["cal"] for r in L); eff = 1 + (to - 1) * (1 + bonus)
    return dict(legs=[r["key"] for r in sorted(L, key=lambda r: r["sortkey"])], to=to, cp=cp, ev=(to * cp - 1) * 100, ev_bonus=(eff * cp - 1) * 100,
                kelly=max(0, min(100, r5(3000 * 0.2 * kelly(eff, cp)))), stake=50, bonus=bonus, deadline=(lambda r: r["date"] + " " + r["ko"])(min(L, key=lambda r: r["sortkey"])),
                last=(lambda r: r["date"] + " " + r["ko"])(max(L, key=lambda r: r["sortkey"])))
VALUE.sort(key=lambda v: -v["edge"])
seen = set(); VAL = []
for v in VALUE:                                   # one value bet per match and book (the best one)
    if (v["key"], v["book"]) in seen: continue
    seen.add((v["key"], v["book"])); VAL.append(v)
NEAR.sort(key=lambda v: -v["edge"]); seen = set(); NR = []
for v in NEAR:
    if v["key"] in seen: continue
    seen.add(v["key"]); NR.append(v)
days = []
for i_ in range(8):
    dd_ = TODAY + dt.timedelta(days=i_); d = dd_.isoformat()
    R = sorted([r for r in rows if r["day"] == d], key=lambda r: r["sortkey"])
    legs = sorted([r for r in R if r["best"] and r["sharp"] and not r["reserve"] and r["best"]["edge"] >= -11], key=lambda r: -r["score"])   # only matches with an outside benchmark
    days.append(dict(day=d, name=dd_.strftime("%a ") + str(dd_.day) + dd_.strftime(" %b"), n=len(R), n_sharp=sum(r["sharp"] for r in R), n_leagues=len({r["league"] for r in R}), rows=R,
                     long=(build(legs[:7]) if len(legs) >= 7 else build(legs[:6]) if len(legs) >= 6 else None), treble=build(legs[:3]) if len(legs) >= 3 else None, double=build(legs[:2]) if len(legs) >= 2 else None,
                     extras=[r["key"] for r in legs[3:6]], value=[v for v in VAL if v["day"] == d], near=[v for v in NR if v["day"] == d][:6],
                     scanned=sum(1 for v in NEAR if v["day"] == d)))
pool = sorted([r for r in rows if r["day"] > TODAY.isoformat() and r["best"] and r["sharp"] and not r["reserve"] and r["best"]["edge"] >= -11], key=lambda r: -r["score"])
def wk(n):
    L, per = [], collections.Counter()
    for r in pool:
        if per[r["day"]] >= 2: continue
        L.append(r); per[r["day"]] += 1
        if len(L) == n: break
    return build(L) if len(L) == n else None
WEEK = dict(three=wk(3), four=wk(4), five=wk(5), six=wk(6), seven=wk(7))
_f = lambda d: str(d.day) + d.strftime(" %b")
json.dump(dict(where=os.environ.get("SLIPS_WHERE") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), hosted=bool(os.environ.get("SLIPS_WHERE")), now=NOW, built=NOWDT.isoformat(timespec="minutes"), built_label=NOWDT.strftime("%a ") + _f(TODAY), week_label="Week " + _f(TODAY + dt.timedelta(days=1)) + " to " + _f(TODAY + dt.timedelta(days=7)),
               range_label=_f(TODAY) + " to " + _f(TODAY + dt.timedelta(days=7)) + " " + str(TODAY.year), fetched=SH["fetched"], backtest=BT, days=days, weekslip=WEEK, scanned=scanned, n_matches=len(rows), n_leagues=len({r["league"] for r in rows}),
               n_sharp=sum(r["sharp"] for r in rows), n_multi=sum(r["nb"] >= 2 for r in rows), n_vp=sum(1 for r in rows if r["best"] and r["best"].get("vp"))), open("week.json", "w"), default=float)
print("multi-benchmark", sum(r["nb"] >= 2 for r in rows), "bx only", sum(1 for r in rows if r["bench"] == "BetExplorer average"))
print(f"MATCHES {len(rows)} leagues {len({r['league'] for r in rows})} sharp-benchmarked {sum(r['sharp'] for r in rows)} prices scanned {scanned} value bets {len(VAL)}")
R_ = {r["key"]: r for r in rows}
for v in VAL[:12]:
    r = R_[v["key"]]; print(f"  VALUE {r['date']} {r['ko']} {r['league']}: {r['home']} v {r['away']} | {v['pick']} @{v['odds']} {v['book']} fair {v['sharp_odds']:.2f} edge {v['edge']:+.1f}% raw {v['raw_edge']:+.1f}% [{r['bench']}]")
for D in days:
    t, b = D["treble"], D["double"]
    print(f"== {D['name']}: {D['n']} matches / {D['n_leagues']} leagues, sharp {D['n_sharp']}, value {len(D['value'])}" + (f" | treble {t['to']:.2f} win {t['cp']*100:.0f}% EV {t['ev_bonus']:+.1f}% | double {b['to']:.2f} win {b['cp']*100:.0f}% EV {b['ev_bonus']:+.1f}%" if t else ""))
    if t:
        for k in t["legs"]: r = R_[k]; b_ = r["best"]; print(f"     {r['ko']} {r['league']}: {r['home']} v {r['away']}: {b_['pick']} @{b_['odds']} cal {b_['cal']:.3f} edge {b_['edge']:+.1f} [{r['bench']}]")
for k, t in WEEK.items():
    if t: print(f"WEEK {k}: odds {t['to']:.2f} win {t['cp']*100:.0f}% EV {t['ev_bonus']:+.1f}%")
