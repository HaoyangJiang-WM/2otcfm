#!/usr/bin/env bash
# Figure 4 samples: 100-step Velocity Verlet.
# Usage: bash experiments/cifar10/scripts/sample_grid.sh CKPT
set -euo pipefail
cd "$(dirname "$0")/../../.."

CKPT=${1:?"usage: $0 CKPT"}
python -m experiments.cifar10.sample_grid --ckpt "$CKPT" --sampler verlet --steps 100 --out_dir ./samples
