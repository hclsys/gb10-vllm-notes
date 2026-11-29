#!/bin/bash
# run.sh in the same folder does the work; this wrapper logs temps every 5 s and kills it at 90 C

D=$(cd $(dirname $0); pwd)
setsid bash run.sh > run.out 2>&1 < /dev/null & P=$!
while kill -0 $P 2>/dev/null; do
  h=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1); h=$((h/1000))
  echo "$(date +%T),$h,$(nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv,noheader,nounits | tr -d " ")" >> temps.csv
  if [ $h -ge 90 ]; then echo "WATCHDOG $h C at $(date +%T)" >> STATUS; kill -TERM -$P; sleep 5; kill -KILL -$P 2>/dev/null; break; fi
  sleep 5
done
