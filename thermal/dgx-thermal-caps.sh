#!/bin/bash
# DGX Spark thermal caps (11-27 round 2): fast X925 2.0 GHz, small A725 1.6 GHz, schedutil, GPU <= 2000 MHz.
cpupower -c 0-19 frequency-set -g schedutil
cpupower -c 5-9,15-19 frequency-set -u 2000MHz
cpupower -c 0-4,10-14 frequency-set -u 1600MHz
nvidia-smi -lgc 300,2000
