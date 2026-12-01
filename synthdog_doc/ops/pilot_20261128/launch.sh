#!/bin/bash
set -euo pipefail
SDD_RUN=/data/synthdog-doc/pilot-20261128
SDD_LETTER=${1:?arm letter required}
case "$SDD_LETTER" in a|b|c) ;; *) exit 2;; esac
SDD_LABEL="arm-${SDD_LETTER}-v2"
SDD_LOG="$SDD_RUN/eval/$SDD_LABEL"
mkdir -p "$SDD_LOG"
exec 9>"$SDD_LOG/inference.launch.lock"
flock -n 9
test ! -e "$SDD_LOG/inference.intent.json"
SDD_ACCEPT_SHA=$(python3 - "$SDD_RUN" "$SDD_LETTER" "$SDD_LOG" <<'PY'
from pathlib import Path
import datetime,hashlib,json,sys
root,letter,logs=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
path=root/'training'/f'arm-{letter}'/'accepted.json'
content=path.read_bytes()
record=json.loads(content)
if record['status']!='training_accepted': raise ValueError('full training acceptance is required')
if record['arm']!={'a':'A_real_synth','b':'B_synth','c':'C_synth_elements'}[letter]:
    raise ValueError('accepted checkpoint belongs to another arm')
digest=hashlib.sha256(content).hexdigest()
with (logs/'inference.intent.json').open('x') as stream:
    json.dump({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'acceptance_sha256':digest,'checkpoint':record['checkpoint']},stream,indent=2)
print(digest)
PY
)
set +e
brainctl rjob launch --mount=juicefs+s3://aliyun-sh/wangbin02-jfs:/mnt/wangbin02-jfs \
  --group step4_mid_h800 --positive-tags=feature/nvidia-driver=570 \
  --cpu 64 --memory 262144 --gpu 8 --max-wait-duration=24h --volume=/data:/data \
  --image=registry.platform.shaipower.com/shai-core/ocr-serve@sha256:71649e6f65c0d1ed270af856accefb0bb68659f5d0f4bd5fd1c7a5d66a8b6f10 \
  -- bash "/data/synthdog-doc/pilot-20261128/eval_acceptance_bytes_v1/worker.sh" "$SDD_LETTER" "$SDD_ACCEPT_SHA" \
  2>&1 | tee "$SDD_LOG/inference.client.log"
sdd_rc=${PIPESTATUS[0]}
printf '%s\n' "$sdd_rc" > "$SDD_LOG/inference.client_exit"
exit "$sdd_rc"
