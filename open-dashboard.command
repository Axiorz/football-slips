#!/bin/bash
# Double-click this file to open the slips dashboard with saving switched on.
cd "$(dirname "$0")" || exit 1
if ! curl -s -o /dev/null http://127.0.0.1:8765/api/state; then
  nohup python3 serve.py >/dev/null 2>&1 &
  sleep 1
fi
# live value scanner: every 8 minutes; keeps the Mac awake only while it is plugged in.
# Stop or start it from the Value alerts tab; a stop is remembered.
if [ ! -f engine/data/monitor/disabled ] && ! { [ -f engine/data/monitor/pid ] && kill -0 "$(cat engine/data/monitor/pid)" 2>/dev/null; }; then
  nohup caffeinate -s python3 engine/monitor.py >> engine/data/monitor.log 2>&1 &
fi
open "http://127.0.0.1:8765/"
