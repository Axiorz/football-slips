#!/bin/bash
# Double-click this file to open the slips dashboard with saving switched on.
cd "$(dirname "$0")" || exit 1
if ! curl -s -o /dev/null http://127.0.0.1:8765/api/state; then
  nohup python3 serve.py >/dev/null 2>&1 &
  sleep 1
fi
open "http://127.0.0.1:8765/"
