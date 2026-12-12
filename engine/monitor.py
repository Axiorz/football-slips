"""Live value monitor. Every few minutes, for matches kicking off soon:
  1. read live prices at Stevenhills and Value Plus,
  2. build a fair price from Betfair Exchange and the median of 15+ bookmakers (BetExplorer),
  3. raise an alert when a local price is above that fair price by enough,
  4. keep a snapshot log, then settle alerts and score them against the closing fair price and the result.

  python engine/monitor.py            run forever (one scan every SCAN_MIN minutes)
  python engine/monitor.py --once     one scan
  python engine/monitor.py --report   print the running test results
Only public pages are requested; nothing about the user is sent."""
import json, os, re, sys, time, html, difflib, statistics, datetime as dt, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data"); MON = os.path.join(DATA, "monitor"); os.makedirs(MON, exist_ok=True)
ALERTS = os.path.join(MON, "alerts.json"); STATE = os.path.join(MON, "state.json")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
MUT = dt.timezone(dt.timedelta(hours=4))
SCAN_MIN, WINDOW_MIN, MIN_LEAD = 8, 180, 4        # scan every 8 minutes; matches starting within 3 hours; ignore the last 4 minutes
EDGE_ALERT, EDGE_PROBE = 0.03, -0.015             # alert at +3% over fair; fetch the sharp per-match prices from -1.5%
BANKROLL, KELLY_FRACTION, MIN_STAKE, MAX_STAKE = 3000, 0.25, 50, 150
BOOKS = {"Stevenhills": "https://stevenhills.bet", "Value Plus": "https://valueplus.mu"}

def now(): return dt.datetime.now(MUT).replace(tzinfo=None)
def get(url, tries=2, timeout=25, headers=None):
    h = {"User-Agent": UA}; h.update(headers or {})
    for a in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout).read()
        except Exception:
            if a == tries - 1: raise
            time.sleep(1.5)
def load(p, d):
    try: return json.load(open(p))
    except Exception: return d
def save(p, o):
    with open(p + ".tmp", "w") as f: json.dump(o, f, indent=1)
    os.replace(p + ".tmp", p)

def power(odds, total=1.0):
    q = [1 / o for o in odds]; lo, hi = 0.5, 3.0
    for _ in range(50):
        k = (lo + hi) / 2
        if sum(x**k for x in q) > total: lo = k
        else: hi = k
    return [x**k for x in q]

STOP = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "us", "cd", "ud", "sd", "rc", "rcd", "sv", "vfb", "vfl", "tsg", "fsv", "bsc", "1", "07", "04", "05", "1907", "calcio", "club", "de", "the",
        "football", "sk", "fk", "ogc", "aj", "ss", "bc", "cfc", "hsv"}
def norm(n):
    t = [w for w in n.lower().replace("'", "").replace(".", " ").replace("-", " ").split() if w not in STOP]
    return " ".join(t) if t else n.lower()
def sim(a, b):
    a, b = norm(a), norm(b)
    if a == b: return 1.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if a and b and (a in b or b in a or a.split()[0] == b.split()[0]): r = max(r, 0.8)
    return r

# ---------------------------------------------------------------- local bookmakers
def book_window(base, t0):
    """Matches at one bookmaker kicking off inside the window, with their full-time result-market prices."""
    found = {}
    for d in {t0.date(), (t0 + dt.timedelta(minutes=WINDOW_MIN)).date()}:
        ds = f"{d.day:02d}+{d.strftime('%b')}+{d.year}"; p = tp = 1
        while p <= tp:
            j = json.loads(get(f"{base}/webapi/GetSport?sportId=soccer&date={ds}&category=&competitionId=0&pageNo={p}&inclusive=0&matchid=0&periodCode=all"))
            tp = j.get("totalPages") or 1; comps = {}
            for c in (j.get("competitionData") or "").split("|"):
                f = c.split(";")
                if len(f) > 1: comps[f[0]] = f[1]
            for x in (j.get("matchData") or "").split("|"):
                f = x.split(";")
                if len(f) < 11 or " v " not in f[2]: continue
                m = re.match(r"(\d\d) (\w{3}) (\d\d):(\d\d)", f[3])
                if not m: continue
                try: ko = dt.datetime.strptime(f"{m.group(1)} {m.group(2)} {d.year} {m.group(3)}:{m.group(4)}", "%d %b %Y %H:%M")
                except ValueError: continue
                lead = (ko - t0).total_seconds() / 60
                if MIN_LEAD <= lead <= WINDOW_MIN: found[f[0]] = dict(mid=int(f[0]), comp=f[1], league=comps.get(f[1], ""), name=f[2], ko=ko)
            p += 1
    def one(m):
        try:
            d = json.loads(get(f"{base}/webapi/GetMatch?sportId=soccer&competitionId={m['comp']}&matchId={m['mid']}&periodCode=all"))
            px = {}
            for k in d["competitions"][0]["matches"][0]["markets"]:
                if k["periodCode"] != "FT" or k["marketCode"] not in ("CP", "DC", "DB"): continue
                for s in k["selectionList"]:
                    key = {("CP", "H"): "H", ("CP", "D"): "D", ("CP", "A"): "A", ("DC", "HD"): "1X", ("DC", "AD"): "X2", ("DC", "HA"): "12", ("DB", "H"): "DNBH", ("DB", "A"): "DNBA"}.get((k["marketCode"], s["optionCode"]))
                    try: o = float(s["companyOdds"])
                    except (TypeError, ValueError): continue
                    if key and o > 1: px[key] = [o, k["marketBookNo"]]
            m["px"] = px
        except Exception: m["px"] = {}
        return m
    with ThreadPoolExecutor(8) as ex: return [m for m in ex.map(one, found.values()) if "H" in m["px"] and "D" in m["px"] and "A" in m["px"]]

# ---------------------------------------------------------------- benchmark
def bx_day(d):
    out = []
    try: h = get(f"https://www.betexplorer.com/football/next/?year={d.year}&month={d.month}&day={d.day}").decode("utf-8", "ignore")
    except Exception: return out
    for p in re.split(r'(?=<li class="showHide table-main__tournamentLiContent)', h):
        ts = re.search(r'data-ts="(\d+)"[^>]*data-event-id="(\w+)"', p)
        if not ts: continue
        names = re.findall(r'table-main__participant(?:Home|Away)[^>]*>(?:(?!</div>).)*?alt="([^"]*)"', p, re.S)
        shortn = re.findall(r'table-main__truncate ">([^<]*)</p>', p)
        odds = re.findall(r'data-odd="([\d.]+)"', p)
        if len(names) < 2 or len(odds) < 3: continue
        out.append(dict(id=ts.group(2), ko=dt.datetime.fromtimestamp(int(ts.group(1)), MUT).replace(tzinfo=None), home=html.unescape(names[0]), away=html.unescape(names[1]),
                        hs=html.unescape(shortn[0]).strip() if len(shortn) > 1 else "", as_=html.unescape(shortn[1]).strip() if len(shortn) > 1 else "", avg=[float(x) for x in odds[:3]]))
    return out
def bx_match(eid):
    """Per-bookmaker 1X2 prices for one match. Returns (exchange fair probabilities or None, median-of-books fair probabilities or None, number of books)."""
    try: h = json.loads(get(f"https://www.betexplorer.com/match-odds/{eid}/1/1x2/odds/?lang=en", headers={"X-Requested-With": "XMLHttpRequest", "Referer": "https://www.betexplorer.com/"}))["odds"]
    except Exception: return None, None, 0
    ex, books = None, []
    for r in h.split("<tr")[1:]:
        n = re.search(r'class="in-bookmaker-logo-link[^>]*>(?:<input[^>]*>)?([^<]+)</a>', r); od = re.findall(r'data-odd="([\d.]+)"', r)
        if not n or len(od) < 3: continue
        o = [float(x) for x in od[:3]]
        if min(o) <= 1: continue
        over = sum(1 / x for x in o)
        if "Exchange" in n.group(1):
            if 0.97 <= over <= 1.05: ex = power(o)
        elif 1.0 <= over <= 1.12: books.append(power(o))
    med = None
    if len(books) >= 5:
        med = [statistics.median(b[i] for b in books) for i in range(3)]; s = sum(med); med = [x / s for x in med]
    return ex, med, len(books)

def fair_price(match_bx, probe):
    """Consensus fair probabilities (H, D, A), a label, and the number of independent sources."""
    avg = power(match_bx["avg"]) if 1.0 <= sum(1 / x for x in match_bx["avg"]) <= 1.14 else None
    if not probe: return avg, "market average", 1 if avg else 0
    ex, med, n = bx_match(match_bx["id"])
    base = med or avg
    if ex and base and max(abs(a - b) for a, b in zip(ex, base)) < 0.04:
        p = [0.6 * a + 0.4 * b for a, b in zip(ex, base)]; s = sum(p)
        return [x / s for x in p], f"Betfair Exchange + median of {n} bookmakers", 2
    if med: return med, f"median of {n} bookmakers", 1
    return avg, "market average", 1 if avg else 0

def edge_of(key, odds, p):
    H, D, A = p
    if key == "DNBH": return H * odds + D - 1, H
    if key == "DNBA": return A * odds + D - 1, A
    q = {"H": H, "D": D, "A": A, "1X": H + D, "X2": A + D, "12": H + A}[key]
    return q * odds - 1, q
def label(k, h, a):
    return {"H": f"{h} to win", "D": "Draw", "A": f"{a} to win", "1X": f"{h} or Draw (1X)", "X2": f"{a} or Draw (X2)", "12": "No draw (12)", "DNBH": f"{h} (Draw No Bet)", "DNBA": f"{a} (Draw No Bet)"}[k]
def notify(title, body):
    env = load_env(); topic = env.get("NTFY_TOPIC")
    if not topic: return
    try: urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=body.encode(), headers={"Title": title.encode("ascii", "ignore").decode(), "Tags": "soccer"}), timeout=15)
    except Exception: pass
def load_env():
    out = {}
    try:
        for line in open(os.path.join(HERE, ".env")):
            if "=" in line: k, v = line.strip().split("=", 1); out[k] = v
    except Exception: pass
    return out

# ---------------------------------------------------------------- one scan
def scan():
    t0 = now(); alerts = load(ALERTS, []); st = load(STATE, {"scans": 0})
    per_book = {}
    for name, base in BOOKS.items():
        try: per_book[name] = book_window(base, t0)
        except Exception: per_book[name] = []
    bx = [m for d in {t0.date(), (t0 + dt.timedelta(minutes=WINDOW_MIN)).date()} for m in bx_day(d)]
    primary = per_book["Stevenhills"] or per_book["Value Plus"]
    other = {m["name"]: m for m in per_book["Value Plus"]} if per_book["Stevenhills"] else {}
    snaps = []; new = []; matched = 0; probes = 0
    open_alerts = {(a["mid"], a["k"], a["book"]): a for a in alerts if a.get("status") == "open"}
    for m in primary:
        home, away = m["name"].split(" v ", 1); best, bs = None, 0
        for x in bx:
            if abs((x["ko"] - m["ko"]).total_seconds()) > 600: continue
            sh_, sa_ = max(sim(home, x["home"]), sim(home, x["hs"])), max(sim(away, x["away"]), sim(away, x["as_"]))
            if min(sh_, sa_) >= 0.6 and sh_ + sa_ > bs: best, bs = x, sh_ + sa_
        if not best or bs < 1.4: continue
        matched += 1
        books = {"Stevenhills" if per_book["Stevenhills"] else "Value Plus": m["px"]}
        if m["name"] in other: books["Value Plus"] = other[m["name"]]["px"]
        p, src, nsrc = fair_price(best, False)
        if not p: continue
        own = power([m["px"][s][0] for s in "HDA"])
        if max(abs(a - b) for a, b in zip(p, own)) > 0.10: continue                         # benchmark and bookmaker disagree wildly: treat as a mismatch
        top = max((edge_of(k, v[0], p)[0] for px in books.values() for k, v in px.items()), default=-1)
        has_open = any((m["mid"], k, b) in open_alerts for b in books for k in books[b])
        if (top >= EDGE_PROBE or has_open) and probes < 30:
            probes += 1; p2, src2, n2 = fair_price(best, True)
            if p2: p, src, nsrc = p2, src2, n2
        snaps.append(dict(t=t0.isoformat(timespec="seconds"), mid=m["mid"], ko=m["ko"].isoformat(timespec="minutes"), name=m["name"], league=m["league"], fair=[round(x, 4) for x in p], nsrc=nsrc,
                          sh=[m["px"][s][0] for s in "HDA"], vp=[other[m["name"]]["px"][s][0] for s in "HDA"] if m["name"] in other and all(s in other[m["name"]]["px"] for s in "HDA") else None))
        for book, px in books.items():
            for k, (odds, code) in px.items():
                e, q = edge_of(k, odds, p)
                a = open_alerts.get((m["mid"], k, book))
                if a:                                                   # keep the latest fair price: the last one before kick-off is the closing price
                    a["close_fair"] = round(1 / q, 3); a["close_at"] = t0.isoformat(timespec="minutes"); a["last_odds"] = odds
                    continue
                if e >= EDGE_ALERT and 1.25 <= odds <= 5.0 and nsrc >= 2:
                    f = (q * odds - 1) / (odds - 1) if not k.startswith("DNB") else e / (odds - 1)
                    kelly = int(5 * round(BANKROLL * KELLY_FRACTION * max(0, f) / 5))
                    a = dict(id=f"{m['mid']}-{k}-{book[:1]}-{int(time.time())}", status="open", found=t0.isoformat(timespec="minutes"), mid=m["mid"], name=m["name"], home=home, away=away,
                             league=m["league"], ko=m["ko"].isoformat(timespec="minutes"), k=k, pick=label(k, home, away), book=book, code=code, odds=odds, fair_odds=round(1 / q, 3),
                             edge=round(e * 100, 1), kelly=kelly, stake=max(MIN_STAKE, min(MAX_STAKE, kelly)), bench=src, close_fair=round(1 / q, 3), close_at=t0.isoformat(timespec="minutes"))
                    alerts.append(a); new.append(a); open_alerts[(m["mid"], k, book)] = a
    with open(os.path.join(MON, f"snapshots-{t0.date().isoformat()}.jsonl"), "a") as f:
        for s in snaps: f.write(json.dumps(s) + "\n")
    for a in new:
        notify(f"Value: {a['pick']} @ {a['odds']}", f"{a['name']} ({a['league']}), kick-off {a['ko'][11:]}. {a['book']} code {a['code']}. Fair {a['fair_odds']}, edge +{a['edge']}%. Stake MUR {a['stake']}.")
    settle(alerts, t0)
    save(ALERTS, alerts)
    st.update(scans=st.get("scans", 0) + 1, last=t0.isoformat(timespec="seconds"), window=len(primary), matched=matched, probed=probes, new=len(new), took=round((now() - t0).total_seconds()))
    save(STATE, st)
    print(f"{t0:%d %b %H:%M} scan: {len(primary)} matches in window, {matched} with a benchmark, {probes} checked against the exchange, {len(new)} new alerts, {st['took']}s", flush=True)
    for a in new: print(f"   ALERT {a['name']} | {a['pick']} @ {a['odds']} {a['book']} | fair {a['fair_odds']} | +{a['edge']}% | {a['bench']}", flush=True)

# ---------------------------------------------------------------- settle and score
def outcome(k, hg, ag):
    if k in ("DNBH", "DNBA"):
        if hg == ag: return "void"
        return "won" if (hg > ag) == (k == "DNBH") else "lost"
    return "won" if {"H": hg > ag, "D": hg == ag, "A": hg < ag, "1X": hg >= ag, "X2": hg <= ag, "12": hg != ag}[k] else "lost"
def results_for(day):
    out = {}
    try:
        j = json.loads(urllib.request.urlopen(urllib.request.Request("https://stevenhills.bet/webapi/searchresult", data=urllib.parse.urlencode({"SportId": "1", "DateFrom": day.strftime("%d/%m/%Y")}).encode(), headers={"User-Agent": UA}), timeout=25).read())
        for c in j.get("transaction") or []:
            for m in c.get("matches") or []: out[int(m["matchId"])] = (m.get("fullTime") or "").strip()
    except Exception: pass
    return out
def settle(alerts, t0):
    due = [a for a in alerts if a["status"] in ("open", "closed") and dt.datetime.fromisoformat(a["ko"]) <= t0]
    for a in due:
        if a["status"] == "open": a["status"] = "closed"                                   # kicked off: the last fair price recorded stands as the closing price
    wait = [a for a in alerts if a["status"] == "closed" and t0 >= dt.datetime.fromisoformat(a["ko"]) + dt.timedelta(minutes=105)]
    if not wait: return
    cache = {}
    for a in wait:
        ko = dt.datetime.fromisoformat(a["ko"])
        for d in (ko.date(), ko.date() - dt.timedelta(days=1)):
            if d not in cache: cache[d] = results_for(d)
            m = re.fullmatch(r"(\d+)-(\d+)", cache[d].get(a["mid"], ""))
            if m:
                a["score"] = m.group(0); a["res"] = outcome(a["k"], int(m.group(1)), int(m.group(2))); a["status"] = "settled"; break

def report():
    alerts = load(ALERTS, []); st = load(STATE, {})
    done = [a for a in alerts if a["status"] == "settled" and a.get("res") in ("won", "lost")]
    closed = [a for a in alerts if a["status"] in ("closed", "settled") and a.get("close_fair")]
    out = dict(scans=st.get("scans", 0), last=st.get("last"), alerts=len(alerts), open=sum(a["status"] == "open" for a in alerts), settled=len(done))
    if closed: out["avg_price_v_closing_pct"] = round(sum(a["odds"] / a["close_fair"] - 1 for a in closed) / len(closed) * 100, 2); out["beat_closing"] = f"{sum(a['odds'] > a['close_fair'] for a in closed)} of {len(closed)}"
    if done: out["roi_flat_pct"] = round(sum((a["odds"] - 1) if a["res"] == "won" else -1 for a in done) / len(done) * 100, 1); out["won"] = f"{sum(a['res'] == 'won' for a in done)} of {len(done)}"
    # baseline from the snapshot log: backing every favourite at Stevenhills, measured against the last fair price seen for that match
    last = {}
    for f in sorted(os.listdir(MON)):
        if f.startswith("snapshots-"):
            for line in open(os.path.join(MON, f)):
                try: s = json.loads(line); last[s["mid"]] = s
                except Exception: pass
    if last:
        v = []
        for s in last.values():
            i = max(range(3), key=lambda i: s["fair"][i]); v.append(s["sh"][i] * s["fair"][i] - 1)
        out["baseline_favourites_v_fair_pct"] = round(sum(v) / len(v) * 100, 2); out["matches_tracked"] = len(last)
    return out

if __name__ == "__main__":
    if "--report" in sys.argv: print(json.dumps(report(), indent=1)); sys.exit()
    if "--once" in sys.argv: scan(); sys.exit()
    open(os.path.join(MON, "pid"), "w").write(str(os.getpid()))
    while True:
        try: scan()
        except Exception as e: print(f"{now():%d %b %H:%M} scan failed: {e}", flush=True)
        time.sleep(SCAN_MIN * 60)
