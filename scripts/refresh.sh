#!/bin/bash
# One refresh: newest satellite passes in, web/data out. Run from the top of the repository.
# Needs history/ and currents/ (the workflow restores them from the `state` branch); cache/ only saves time.
set -euo pipefail
mkdir -p cache history currents web/data
WORKERS=${WORKERS:-8} timeout 1500 python -W ignore pipeline/fetch.py 8 | grep -vE '^l2p' | tail -15
rm -f web/data/d20*.json
timeout 900 python -W ignore pipeline/build.py | grep '^{"sst"'
rm -f web/data/score.json
find cache -mtime +12 ! -name '*1d_night*' -delete; find cache -mtime +100 -delete
python scripts/check.py
