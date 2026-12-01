#!/bin/bash
# Claims jobs from queue.txt ("est_minutes<TAB>command") that fit in the remaining time budget; exits when none fits.
cd /home/claude/prng
BUDGET=${BUDGET:-112}; start=$(date +%s)
while true; do
  el=$(( ($(date +%s) - start) / 60 )); rem=$((BUDGET - el))
  job=$(flock camp/queue.lock python3 - "$rem" <<'PY'
import sys
rem=int(sys.argv[1]); L=open('camp/queue.txt').read().splitlines()
for i,l in enumerate(L):
    if not l.strip(): continue
    e,c=l.split('\t',1)
    if int(e)<=rem:
        open('camp/queue.txt','w').write('\n'.join(L[:i]+L[i+1:])+'\n'); print(c); break
PY
)
  [ -z "$job" ] && { echo "worker exit after ${el} min"; exit 0; }
  echo "$(date +%H:%M) START $job" >> camp/log.txt
  bash -c "$job"; rc=$?
  echo "$(date +%H:%M) END rc=$rc $job" >> camp/log.txt
done
