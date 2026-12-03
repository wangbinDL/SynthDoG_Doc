#!/bin/bash
# usage: launch_cpu.sh <worker.sh> <cpu> <mem_mib> [group]   (hw910_edge -> step4_mid_h800 -> step_encoder -> core); in tmux
set -euo pipefail
W=$1; CPU=$2; MEM=$3; G=${4:-hw910_edge}
GRP=(); [ "$G" != core ] && GRP=(--group "$G")
exec rlaunch "${GRP[@]}" --cpu "$CPU" --memory "$MEM" --gpu 0 --max-wait-duration=10m \
  --negative-tags=node/cpu-0119.host.platform.basemind.com \
  --mount="juicefs+s3://aliyun-sh/wangbin02-jfs:/mnt/wangbin02-jfs" -- bash "$W"
