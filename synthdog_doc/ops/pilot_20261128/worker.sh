#!/bin/bash
set -euo pipefail
SDD_RUN=/data/synthdog-doc/pilot-20261128
SDD_ASSETS=/mnt/wangbin02-jfs/processed/synthdog_doc/pilot-20261128-v1
SDD_LETTER=${1:?arm letter required}
SDD_ACCEPT_SHA=${2:?accepted training digest required}
case "$SDD_LETTER" in a|b|c) ;; *) exit 2;; esac
SDD_LABEL="arm-${SDD_LETTER}-v2"
SDD_LOG="$SDD_RUN/eval/$SDD_LABEL"
mkdir -p "$SDD_LOG"
exec > >(tee -a "$SDD_LOG/inference.worker.log") 2>&1
exec 9>"$SDD_LOG/inference.worker.lock"
flock -n 9
trap 'sdd_rc=$?; printf "%s\n" "$sdd_rc" > "$SDD_LOG/inference.business_exit"' EXIT
mountpoint -q /mnt/wangbin02-jfs
SDD_CHECKPOINT=$(python3 - "$SDD_RUN" "$SDD_LETTER" "$SDD_ACCEPT_SHA" <<'PY'
from pathlib import Path
import hashlib,json,sys
root,letter,expected=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
path=root/'training'/f'arm-{letter}'/'accepted.json'
content=path.read_bytes()
if hashlib.sha256(content).hexdigest()!=expected:
    raise ValueError('training acceptance changed after evaluation submission')
accepted=json.loads(content)
if accepted['status']!='training_accepted': raise ValueError('final training acceptance is missing')
if accepted['arm']!={'a':'A_real_synth','b':'B_synth','c':'C_synth_elements'}[letter]:
    raise ValueError('accepted checkpoint belongs to another arm')
checkpoint=Path(accepted['checkpoint'])
integrity=accepted['checkpoint_integrity']
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''): digest.update(block)
    return digest.hexdigest()
for name,item in integrity['files'].items():
    if (checkpoint/name).stat().st_size!=item['bytes'] or sha(checkpoint/name)!=item['sha256']:
        raise ValueError('accepted checkpoint weights changed before inference')
for name,expected in integrity['metadata_sha256'].items():
    if sha(checkpoint/name)!=expected: raise ValueError('accepted checkpoint metadata changed')
gate=json.loads((root/'full_eval_allowed_v2.json').read_text())
contract=Path('/mnt/wangbin02-jfs/processed/synthdog_doc/pilot-20261128-v1/eval_contract_v2/MANIFEST.json')
if gate['status']!='verified' or sha(contract)!=gate['full_contract_sha256']:
    raise ValueError('evaluation contract differs from the accepted baseline')
print(checkpoint)
PY
)
python3 -u "$SDD_RUN/runtime_eval_v2/run_pilot_eval.py" \
  --contract "$SDD_ASSETS/eval_contract_v2" --runtime "$SDD_RUN/runtime_eval_v2" \
  --model "$SDD_CHECKPOINT" --label "$SDD_LABEL" \
  --out "$SDD_ASSETS/eval_inference/$SDD_LABEL" --logs "$SDD_LOG"
echo "SDD_TRAINED_SIX_INFERENCES_DONE $SDD_LABEL"
