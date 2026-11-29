#!/usr/bin/env bash
# Tải CIC-IDS2017 bản TrafficLabelling (có IP, cổng, timestamp), khoảng 1,2 GB.
# Nguồn gốc: https://www.unb.ca/cic/datasets/ids-2017.html (GeneratedLabelledFlows).
# Bên dưới là bản sao trên GitHub LFS; tổng số dòng phải là 3.119.353 (gồm dòng tiêu đề và dòng trống).
set -euo pipefail
DATA_DIR="${1:-data}"
mkdir -p "$DATA_DIR/cic_tl"
B=https://media.githubusercontent.com/media/shaswata09/CAPoW/main/Data/CIC-IDS2017
for f in Monday-WorkingHours Tuesday-WorkingHours Wednesday-workingHours \
         Thursday-WorkingHours-Morning-WebAttacks Thursday-WorkingHours-Afternoon-Infilteration \
         Friday-WorkingHours-Morning Friday-WorkingHours-Afternoon-PortScan Friday-WorkingHours-Afternoon-DDos; do
  out="$DATA_DIR/cic_tl/$f.pcap_ISCX.csv"
  [ -s "$out" ] && echo "skip $f" || { echo "get  $f"; curl -fsSL -o "$out" "$B/$f.pcap_ISCX.csv"; }
done
