#!/usr/bin/env bash
# Train VTV-FM on CIFAR-10.
#   OBJECTIVE=full (default): L_acc + 0.1 L_va + 0.1 L_xv + 0.1 L_ADM   (Table 4, last row)
#   OBJECTIVE=acc           : acceleration matching only               (Table 3)
#   OBJECTIVE=acc_cons      : L_acc + consistency                       (Table 4)
#   OBJECTIVE=acc_adm       : L_acc + ADM                               (Table 4)
set -euo pipefail
cd "$(dirname "$0")/../../.."

OBJECTIVE=${OBJECTIVE:-full}
case "$OBJECTIVE" in
  full)     W="--lambda_va 0.1 --lambda_xv 0.1 --lambda_adm 0.1" ;;
  acc)      W="--lambda_va 0   --lambda_xv 0   --lambda_adm 0"   ;;
  acc_cons) W="--lambda_va 0.1 --lambda_xv 0.1 --lambda_adm 0"   ;;
  acc_adm)  W="--lambda_va 0   --lambda_xv 0   --lambda_adm 0.1" ;;
  *) echo "unknown OBJECTIVE=$OBJECTIVE"; exit 1 ;;
esac

python -m experiments.cifar10.train \
  --output_dir "./results/cifar10/vtvfm_${OBJECTIVE}" \
  --pairing ot --ot_method sinkhorn \
  --sigma_v0 1.0 --horizon_T 1.0 \
  --batch_size 256 --total_steps 400001 --save_step 40000 \
  $W "$@"
