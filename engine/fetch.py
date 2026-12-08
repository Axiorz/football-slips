"""Downloads everything the engine needs into data/:
  sh_all.json, vp_all.json  every football match and price for the next 8 days at Stevenhills and Value Plus
  fd/*.csv                  results, xG and benchmark odds from football-data.co.uk
  bx.json                   market-average odds from BetExplorer
Only public pages are requested; nothing about the user is sent."""
import json, os, re, sys, time, html, datetime as dt, urllib.request, urllib.parse, urllib.error
from concurrent.futures import ThreadPoolExecutor

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
MUT = dt.timezone(dt.timedelta(hours=4)); TODAY = dt.datetime.now(MUT).date()
WANT = {"CP", "UO", "BT", "DC", "DB"}

def step(msg):
    print(msg, flush=True)
    open(os.path.join(DATA, "step.txt"), "w").write(msg)

def get(url, tries=3, timeout=30):
    for a in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout).read()
        except Exception:
            if a == tries - 1: raise
            time.sleep(1.5 * (a + 1))

def scrape(base, name):
    matches, comps = {}, {}
    for i in range(8):
        d = TODAY + dt.timedelta(days=i); ds = f"{d.day:02d}+{d.strftime('%b')}+{d.year}"; p = tp = 1
        while p <= tp:
            j = json.loads(get(f"{base}/webapi/GetSport?sportId=soccer&date={ds}&category=&competitionId=0&pageNo={p}&inclusive={1 if i == 7 else 0}&matchid=0&periodCode=all"))
            tp = j.get("totalPages") or 1
            for c in (j.get("competitionData") or "").split("|"):
                f = c.split(";")
                if len(f) > 1 and f[1]: comps[f[0]] = f[1]
            for x in (j.get("matchData") or "").split("|"):
                f = x.split(";")
                if len(f) > 10 and f[0] not in matches: matches[f[0]] = dict(id=f[0], comp=f[1], name=f[2], time=f[3])
            p += 1
    def one(m):
        try:
            d = json.loads(get(f"{base}/webapi/GetMatch?sportId=soccer&competitionId={m['comp']}&matchId={m['id']}&periodCode=all"))
            mm = d["competitions"][0]["matches"][0]
            mk = [dict(code=k["marketCode"], book=k["marketBookNo"], line=k["marketLine"], sel=[[s["optionCode"], s["optionLine"], s["companyOdds"]] for s in k["selectionList"]])
                  for k in mm["markets"] if k["periodCode"] == "FT" and k["marketCode"] in WANT]
            return dict(m, league=comps.get(m["comp"], ""), markets=mk)
        except Exception as e:
            return dict(m, league=comps.get(m["comp"], ""), err=str(e))
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(one, matches.values()))
    ok = [r for r in res if not r.get("err")]
    if len(ok) < 20: raise RuntimeError(f"{name}: only {len(ok)} matches came back")
    json.dump(dict(fetched=dt.datetime.now(dt.timezone.utc).isoformat(), total=len(res), matches=res), open(os.path.join(DATA, name), "w"))
    return len(ok)

def football_data():
    os.makedirs(os.path.join(DATA, "fd"), exist_ok=True)
    y = TODAY.year if TODAY.month >= 7 else TODAY.year - 1
    cur, prev = f"{y % 100:02d}{(y + 1) % 100:02d}", f"{(y - 1) % 100:02d}{y % 100:02d}"
    jobs = [("fixtures.csv", "https://www.football-data.co.uk/fixtures.csv", 0)]
    for div in ("E0", "SP1", "I1", "D1", "F1"):
        jobs.append((f"{cur}_{div}.csv", f"https://www.football-data.co.uk/mmz4281/{cur}/{div}.csv", 12))
        jobs.append((f"{prev}_{div}.csv", f"https://www.football-data.co.uk/mmz4281/{prev}/{div}.csv", 24 * 30))
    n = 0
    for fn, url, max_age_h in jobs:
        p = os.path.join(DATA, "fd", fn)
        if os.path.exists(p) and os.path.getsize(p) > 500 and (time.time() - os.path.getmtime(p)) / 3600 < max_age_h: continue
        try:
            b = get(url)
            if len(b) > 500: open(p, "wb").write(b); n += 1
        except Exception:
            pass                                             # keep the previous copy
    return n

def betexplorer():
    out = {}; path = os.path.join(DATA, "bx.json"); failed = 0
    try:                                             # keep earlier results for matches still to come, so one failed page does not wipe a day
        for x in json.load(open(path)):
            if x.get("mut", "") >= TODAY.isoformat(): out[x["id"]] = x
    except Exception: pass
    for i in range(9):
        d = TODAY + dt.timedelta(days=i); h = ""
        for attempt in range(3):                     # the site sometimes returns an empty or blocked page: retry with a pause
            try: h = get(f"https://www.betexplorer.com/football/next/?year={d.year}&month={d.month}&day={d.day}", tries=1).decode("utf-8", "ignore")
            except Exception: h = ""
            if h.count('data-odd="') >= 3: break
            time.sleep(4 * (attempt + 1))
        if h.count('data-odd="') < 3: failed += 1; continue
        leagues = [(m.start(), html.unescape(m.group(2)) + " - " + html.unescape(m.group(1))) for m in re.finditer(r'data-league-name="([^"]*)"[^>]*data-country-name="([^"]*)"', h)]
        pos = 0
        for p in re.split(r'(?=<li class="showHide table-main__tournamentLiContent)', h):
            start = pos; pos += len(p)
            ts = re.search(r'data-ts="(\d+)"[^>]*data-event-id="(\w+)"', p)
            if not ts: continue
            names = re.findall(r'table-main__participant(?:Home|Away)[^>]*>(?:(?!</div>).)*?alt="([^"]*)"', p, re.S)
            shortn = re.findall(r'table-main__truncate ">([^<]*)</p>', p)
            odds = re.findall(r'data-odd="([\d.]+)"(?: data-odd-max="([\d.]+)")?', p)
            if len(names) < 2 or len(odds) < 3: continue
            lg = [l for s, l in leagues if s < start]
            t = dt.datetime.fromtimestamp(int(ts.group(1)), MUT)
            out[ts.group(2)] = dict(id=ts.group(2), league=lg[-1] if lg else "", mut=t.strftime("%Y-%m-%d %H:%M"), home=html.unescape(names[0]), away=html.unescape(names[1]),
                                    hs=html.unescape(shortn[0]).strip() if len(shortn) > 1 else "", as_=html.unescape(shortn[1]).strip() if len(shortn) > 1 else "",
                                    avg=[float(o[0]) for o in odds[:3]], mx=[float(o[1]) if o[1] else None for o in odds[:3]])
        time.sleep(1)
    if out: json.dump(list(out.values()), open(path, "w"))
    if failed: print(f"BetExplorer: {failed} of 9 day pages could not be read", flush=True)
    return len(out)

def football_data_org():
    """Recent results for ten competitions from football-data.org (free plan: 10 requests a minute).
    The key is read from engine/.env and sent only to that service."""
    env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"); token = ""
    if os.path.exists(env):
        for line in open(env):
            if line.startswith("FOOTBALL_DATA_TOKEN="): token = line.split("=", 1)[1].strip()
    token = token or os.environ.get("FOOTBALL_DATA_TOKEN", "")
    if not token: return 0
    out = {}; d0 = (TODAY - dt.timedelta(days=75)).isoformat(); d1 = TODAY.isoformat()
    for code in ("PL", "ELC", "PD", "SA", "BL1", "FL1", "DED", "PPL", "CL", "BSA"):
        url = f"https://api.football-data.org/v4/competitions/{code}/matches?status=FINISHED&dateFrom={d0}&dateTo={d1}"
        for attempt in range(2):
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers={"X-Auth-Token": token, "User-Agent": UA}), timeout=30)
                j = json.loads(r.read())
                out[code] = [dict(date=m["utcDate"][:10], home=m["homeTeam"].get("name") or "", hs=m["homeTeam"].get("shortName") or "", away=m["awayTeam"].get("name") or "",
                                  as_=m["awayTeam"].get("shortName") or "", hg=m["score"]["fullTime"]["home"], ag=m["score"]["fullTime"]["away"])
                             for m in j.get("matches", []) if m["score"]["fullTime"]["home"] is not None]
                left = r.headers.get("X-Requests-Available-Minute"); reset = r.headers.get("X-RequestCounter-Reset")
                if left is not None and int(left) <= 1: time.sleep(int(reset or 60) + 1)      # stay inside the service's rate limit
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt == 0: time.sleep(int(e.headers.get("X-RequestCounter-Reset") or 60) + 1); continue
                break
            except Exception:
                break
    if out: json.dump(out, open(os.path.join(DATA, "fdo.json"), "w"))
    return sum(len(v) for v in out.values())

if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    step("reading Stevenhills prices"); n1 = scrape("https://stevenhills.bet", "sh_all.json")
    step("reading Value Plus prices")
    try: n2 = scrape("https://valueplus.mu", "vp_all.json")
    except Exception:
        n2 = 0
        if not os.path.exists(os.path.join(DATA, "vp_all.json")): json.dump(dict(fetched="", matches=[]), open(os.path.join(DATA, "vp_all.json"), "w"))
    step("downloading benchmark odds"); n3 = football_data(); n4 = betexplorer()
    step("reading recent form"); n5 = football_data_org(); print(f"football-data.org results {n5}", flush=True)
    print(f"Stevenhills {n1} matches, Value Plus {n2}, football-data files updated {n3}, BetExplorer {n4} matches", flush=True)
