#!/bin/bash
# undo the 11-27 thermal caps
sudo systemctl disable --now dgx-thermal-caps.service
sudo rm -f /etc/systemd/system/dgx-thermal-caps.service /usr/local/sbin/dgx-thermal-caps.sh
sudo systemctl unmask nv-cpu-governor.service
sudo cpupower -c 0-19 frequency-set -g performance
sudo cpupower -c 5-9,15-19 frequency-set -u 3900MHz
sudo cpupower -c 0-4,10-14 frequency-set -u 2808MHz
sudo nvidia-smi -rgc
