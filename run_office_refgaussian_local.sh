#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${SCRIPT_DIR}" == /mnt/f/wsl/ref-mv ]]; then
  cd "${REF_MV_WSL_ROOT:-${HOME}/ref-mv}"
else
  cd "${SCRIPT_DIR}"
fi
source scripts/env.sh

# Local WSL auxiliary run; intentionally not part of the tracked experiment suite.
DATASET="/mnt/f/wsl/ref-mv/data/office_0422_refgaussian_60views_gtfix"

CUDA_VISIBLE_DEVICES=0 "${REF_MV_PYTHON}" third_party/ref_gaussian/train.py \
    -s "${DATASET}" \
    --eval \
    --iterations 20000 \
    --save_iterations 20000 \
    --indirect_from_iter 10000 \
    --volume_render_until_iter 0 \
    --initial 1 \
    --init_until_iter 3000 \
    --lambda_normal_smooth 0.45 \
    -r 4
