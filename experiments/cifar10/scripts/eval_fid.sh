#!/usr/bin/env bash
# FID-50k with every solver of Tables 3 and 4 for one checkpoint.
# Usage: bash experiments/cifar10/scripts/eval_fid.sh CKPT
set -euo pipefail
cd "$(dirname "$0")/../../.."

CKPT=${1:?"usage: $0 CKPT"}
mkdir -p logs
for S in euler heun taylor2 verlet; do
  python -m experiments.cifar10.eval_fid --ckpt "$CKPT" --sampler "$S" --steps 100 2>&1 | tee "logs/fid_${S}100.log"
done
python -m experiments.cifar10.eval_fid --ckpt "$CKPT" --sampler dopri5 2>&1 | tee logs/fid_dopri5.log
