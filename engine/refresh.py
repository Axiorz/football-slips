"""One full refresh: download prices and benchmarks, run the engine, rebuild ../index.html.
Run with the folder's own Python:  engine/venv/bin/python engine/refresh.py"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)

def step(msg):
    print(msg, flush=True); open(os.path.join(DATA, "step.txt"), "w").write(msg)

def run(script, label):
    step(label)
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], capture_output=True, text=True)
    sys.stdout.write(r.stdout[-3000:])
    if r.returncode != 0:
        err = (r.stderr.strip().splitlines() or ["failed"])[-1]
        step(f"{label} failed: {err}"); sys.stderr.write(r.stderr[-3000:]); sys.exit(1)

run("fetch.py", "reading prices")
run("engine.py", "pricing every match")
run("build.py", "building the page")
step("done")
