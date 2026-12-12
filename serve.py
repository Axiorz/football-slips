#!/usr/bin/env python3
"""Tiny local server for the slips dashboard. Serves this folder on http://127.0.0.1:8765
and saves the My bets log to my-bets.json next to this file. "Refresh results" asks stevenhills.bet for full-time
scores (a date and sport id only) and settles each logged match. Your bets themselves never leave this computer."""
import json, os, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "my-bets.json")
PORT = 8765

import re, datetime as dt, urllib.request, urllib.parse
RESULTS_URL = "https://stevenhills.bet/webapi/searchresult"

def fetch_results(day):
    """Full-time scores published by Stevenhills for one date (dd/mm/yyyy), keyed by their match id."""
    body = urllib.parse.urlencode({"SportId": "1", "DateFrom": day.strftime("%d/%m/%Y")}).encode()
    req = urllib.request.Request(RESULTS_URL, data=body, headers={"User-Agent": "Mozilla/5.0"})
    out = {}
    try:
        j = json.loads(urllib.request.urlopen(req, timeout=25).read())
        for c in j.get("transaction") or []:
            for m in c.get("matches") or []:
                out[int(m["matchId"])] = {"ft": (m.get("fullTime") or "").strip(), "notes": (m.get("notes") or "").strip()}
    except Exception:
        pass
    return out

import difflib, html as _html
UA2 = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
def fetch_backup(day):
    """Second source: finished scores from BetExplorer's results page for one date. Returns (kick-off in MUT, home, away, hg, ag).
    Rows marked as decided in extra time or on penalties are skipped, because bets settle on 90 minutes."""
    out = []
    try:
        h = urllib.request.urlopen(urllib.request.Request(f"https://www.betexplorer.com/football/results/?year={day.year}&month={day.month}&day={day.day}", headers={"User-Agent": UA2}), timeout=30).read().decode("utf-8", "ignore")
    except Exception:
        return out
    pat = re.compile(r'<tr[^>]*data-dt="(\d+),(\d+),(\d+),(\d+),(\d+)"[^>]*>\s*<td class="table-main__tt">.*?<a href="/football/[^"]+">(.*?)</a></td>\s*<td class="table-main__result">(.*?)</td>', re.S)
    for d, mo, y, hh, mi, names, res in pat.findall(h):
        txt = re.sub(r"<[^>]+>", "", res).strip(); m = re.fullmatch(r"(\d+):(\d+)", txt)
        nm = _html.unescape(re.sub(r"<[^>]+>", "", names))
        if not m or " - " not in nm: continue
        home, away = nm.split(" - ", 1)
        ko = dt.datetime(int(y), int(mo), int(d), int(hh), int(mi)) + dt.timedelta(hours=3)        # page times are CET; Mauritius is 3 hours ahead
        out.append((ko, home.strip(), away.strip(), int(m.group(1)), int(m.group(2))))
    return out
def _sim(a, b):
    a, b = a.lower(), b.lower()
    if a in b or b in a or a.split()[0] == b.split()[0]: return 0.85
    return difflib.SequenceMatcher(None, a, b).ratio()

def outcome(k, hg, ag):
    t = hg + ag
    if k in ("DNBH", "DNBA"):
        if hg == ag: return "void"
        return "won" if (hg > ag) == (k == "DNBH") else "lost"
    if len(k) == 3 and k[0] in "UO" and k[1].isdigit():
        n = int(k[1]); return "won" if ((t <= n) if k[0] == "U" else (t > n)) else "lost"
    ok = {"H": hg > ag, "D": hg == ag, "A": hg < ag, "1X": hg >= ag, "X2": hg <= ag, "12": hg != ag, "BY": hg > 0 and ag > 0, "BN": hg == 0 or ag == 0}.get(k)
    return None if ok is None else ("won" if ok else "lost")

def update_closing(state):
    """For logged legs whose match has not started, record the latest fair price. The last one seen before kick-off stands as the closing price."""
    try: week = json.load(open(os.path.join(HERE, "engine", "data", "week.json")))
    except Exception: return False
    rows = {r["mid"]: r for d in week.get("days", []) for r in d.get("rows", [])}
    changed = False
    for b in state.get("bets", []):
        for l in b.get("legs") if isinstance(b.get("legs"), list) else []:
            r = rows.get(l.get("mid"))
            f = (r or {}).get("fairs", {}).get(l.get("k"))
            if f and (l.get("close") != f or l.get("close_at") != week.get("built")):
                l["close"], l["close_at"], l["close_nb"] = f, week.get("built"), r.get("nb", 0); changed = True
    return changed

def settle(state):
    today = dt.date.today(); need = set()
    for b in state.get("bets", []):
        for l in b.get("legs") if isinstance(b.get("legs"), list) else []:
            if (l.get("res") in ("won", "lost", "void") and l.get("score_src") != "BetExplorer") or not l.get("mid") or not l.get("iso"): continue
            try: d = dt.date.fromisoformat(l["iso"])
            except ValueError: continue
            for x in (d, d - dt.timedelta(days=1)):
                if today - dt.timedelta(days=7) <= x <= today: need.add(x)
    res = {}
    for d in sorted(need): res.update(fetch_results(d))
    checked = filled = 0; backup = {}
    for b in state.get("bets", []):
        legs = b.get("legs") if isinstance(b.get("legs"), list) else []
        for l in legs:
            backup_only = l.get("score_src") == "BetExplorer"
            if (l.get("res") in ("won", "lost", "void") and not backup_only) or not l.get("mid"): continue
            if not backup_only: checked += 1
            r = res.get(int(l["mid"]))
            m = re.fullmatch(r"(\d+)-(\d+)", r["ft"]) if r else None
            if m:                                             # the bookmaker's own result always wins
                o = outcome(l.get("k", ""), int(m.group(1)), int(m.group(2)))
                l["score"] = r["ft"]; l["score_src"] = "Stevenhills"
                if o:
                    if not backup_only: filled += 1
                    l["res"] = o
                continue
            if backup_only or not l.get("iso") or not l.get("ko"): continue
            try: ko = dt.datetime.fromisoformat(l["iso"] + "T" + l["ko"])
            except ValueError: continue
            if dt.datetime.now() < ko + dt.timedelta(minutes=105): continue          # not finished yet
            for d in {ko.date(), (ko - dt.timedelta(hours=3)).date()}:
                if d not in backup: backup[d] = fetch_backup(d)
            best, bs = None, 0
            for bko, bh, ba, hg, ag in [x for d in {ko.date(), (ko - dt.timedelta(hours=3)).date()} for x in backup[d]]:
                if abs((bko - ko).total_seconds()) > 900: continue
                sh_, sa_ = _sim(l.get("home", ""), bh), _sim(l.get("away", ""), ba)
                if min(sh_, sa_) >= 0.6 and sh_ + sa_ > bs: best, bs = (hg, ag), sh_ + sa_
            if best and bs >= 1.4:
                o = outcome(l.get("k", ""), *best)
                l["score"] = f"{best[0]}-{best[1]}"; l["score_src"] = "BetExplorer"
                if o: l["res"] = o; filled += 1
        if legs and not b.get("manual"):
            rs = [l.get("res") for l in legs]
            if "lost" in rs: b["status"], b["paid"] = "lost", 0
            elif all(x in ("won", "void") for x in rs):
                odds = 1.0
                for l in legs:
                    if l["res"] == "won": odds *= float(l.get("odds") or 1)
                b["status"], b["paid"] = ("won", round(float(b.get("stake") or 0) * odds)) if "won" in rs else ("void", 0)
    state["checked_at"] = dt.datetime.now().isoformat(timespec="seconds")
    return checked, filled

import subprocess, time
ENGINE = os.path.join(HERE, "engine")
JOB = {"proc": None}
def start_refresh():
    p = JOB["proc"]
    if p is not None and p.poll() is None: return False
    py = os.path.join(ENGINE, "venv", "bin", "python")
    os.makedirs(os.path.join(ENGINE, "data"), exist_ok=True)
    log = open(os.path.join(ENGINE, "data", "refresh.log"), "w")
    JOB["proc"] = subprocess.Popen([py if os.path.exists(py) else sys.executable, os.path.join(ENGINE, "refresh.py")], stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    return True
def refresh_status():
    p = JOB["proc"]
    try: step = open(os.path.join(ENGINE, "data", "step.txt")).read().strip()
    except Exception: step = ""
    if p is None: return {"running": False, "ok": None, "step": step}
    rc = p.poll()
    return {"running": rc is None, "ok": (rc == 0) if rc is not None else None, "step": step}

def monitor_pid():
    """PID of the running scanner, or None. Uses the scanner's own pid file, so nothing else is ever touched."""
    try:
        pid = int(open(os.path.join(ENGINE, "data", "monitor", "pid")).read().strip()); os.kill(pid, 0)
        out = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
        return pid if "monitor.py" in out else None
    except Exception:
        return None

class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=HERE, **k)
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)
    def end_headers(self):
        if self.path.split("?")[0] in ("/", "/index.html"): self.send_header("Cache-Control", "no-store")
        super().end_headers()
    def do_GET(self):
        if self.path.split("?")[0] == "/api/state":
            try: data = json.load(open(STATE))
            except Exception: data = {"bets": [], "budget": 100}
            try:
                if update_closing(data):
                    with open(STATE + ".tmp", "w") as f: json.dump(data, f, indent=1)
                    os.replace(STATE + ".tmp", STATE)
            except Exception: pass
            return self._json(200, data)
        if self.path.split("?")[0] == "/api/refresh-status": return self._json(200, refresh_status())
        if self.path.split("?")[0] == "/api/alerts":
            try:
                sys.path.insert(0, ENGINE) if ENGINE not in sys.path else None
                import monitor
                al = monitor.load(monitor.ALERTS, [])
                return self._json(200, {"report": monitor.report(), "alerts": sorted(al, key=lambda a: a["found"], reverse=True)[:80],
                                        "running": bool(monitor_pid())})
            except Exception as e:
                return self._json(200, {"report": {}, "alerts": [], "running": False, "error": str(e)})
        return super().do_GET()
    def do_POST(self):
        if self.path == "/api/refresh-odds": return self._json(200, {"started": start_refresh()})
        if self.path in ("/api/monitor/stop", "/api/monitor/start"):
            flag = os.path.join(ENGINE, "data", "monitor", "disabled"); os.makedirs(os.path.dirname(flag), exist_ok=True)
            if self.path.endswith("stop"):
                open(flag, "w").write("stopped from the dashboard\n")                 # remembered, so opening the dashboard does not restart it
                pid = monitor_pid()
                if pid: os.kill(pid, 15)
            else:
                if os.path.exists(flag): os.remove(flag)
                if not monitor_pid():
                    log = open(os.path.join(ENGINE, "data", "monitor.log"), "a")
                    subprocess.Popen(["caffeinate", "-s", "python3", os.path.join("engine", "monitor.py")], stdout=log, stderr=subprocess.STDOUT, cwd=HERE, start_new_session=True)
            time.sleep(0.6)
            return self._json(200, {"running": bool(monitor_pid())})
        if self.path not in ("/api/state", "/api/refresh"): return self._json(404, {"ok": False})
        n = int(self.headers.get("Content-Length") or 0)
        if n > 2_000_000: return self._json(413, {"ok": False})
        try:
            data = json.loads(self.rfile.read(n))
            assert isinstance(data, dict) and isinstance(data.get("bets"), list)
        except Exception:
            return self._json(400, {"ok": False})
        tmp = STATE + ".tmp"
        with open(tmp, "w") as f: json.dump(data, f, indent=1)
        os.replace(tmp, STATE)
        if self.path == "/api/refresh":
            update_closing(data)
            data["checked"], data["filled"] = settle(data)
            with open(tmp, "w") as f: json.dump(data, f, indent=1)
            os.replace(tmp, STATE)
            return self._json(200, data)
        self._json(200, {"ok": True})

if __name__ == "__main__":
    try: srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    except OSError: sys.exit(f"Port {PORT} is already in use: the dashboard server is probably running already.")
    print(f"Dashboard: http://127.0.0.1:{PORT}/  (bets are saved to {STATE})")
    srv.serve_forever()
