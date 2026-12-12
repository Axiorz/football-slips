"""Downloads historical results and odds from football-data.co.uk: 22 divisions, 2014/15 onwards."""
import os, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); os.makedirs(D, exist_ok=True)
DIVS = ["E0", "E1", "E2", "E3", "EC", "SC0", "SC1", "SC2", "SC3", "D1", "D2", "I1", "I2", "SP1", "SP2", "F1", "F2", "N1", "B1", "P1", "T1", "G1"]
SEASONS = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2014, 2027)]
UA = "Mozilla/5.0"
n = 0
for s in SEASONS:
    for d in DIVS:
        p = os.path.join(D, f"{s}_{d}.csv")
        if os.path.exists(p) and os.path.getsize(p) > 800 and s != SEASONS[-1]: continue
        try:
            b = urllib.request.urlopen(urllib.request.Request(f"https://www.football-data.co.uk/mmz4281/{s}/{d}.csv", headers={"User-Agent": UA}), timeout=40).read()
            if len(b) > 800: open(p, "wb").write(b); n += 1
        except Exception as e:
            print("miss", s, d, str(e)[:60], flush=True)
        time.sleep(0.4)
print("downloaded", n, "files; total", len(os.listdir(D)), flush=True)
