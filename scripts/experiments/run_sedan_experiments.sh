#!/usr/bin/env bash
# 历史脚本日期 2026-12-12（迁移前文件修改日，非每组实际运行日）
# 目的  比较真实场景不同接入时机
# 数据集  sedan（data/ref_real/sedan）
# 条件  r8，Ref 20k，J20/J10/J3 目标 30k。无材质 GT，区分计划与完成状态。
# 输出核对  以实际运行目录、cfg_args 和日志为准。
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

# 12.12 | Sedan，原版 Ref 20k 后依次跑三组无 GT Coord Joint。
SCENE=sedan
DATASET="${REF_MV_ROOT}/data/ref_real/${SCENE}"
OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
COORD_BOUNDS="${OUTPUT_ROOT}/coord_bounds.json"

# 沿用官方 ref_real 路径触发的无界网格提取。
mkdir -p "${REF_MV_ROOT}/data/ref_real"
if [[ ! -e "${DATASET}" && ! -L "${DATASET}" ]]; then
  ln -s ../sedan "${DATASET}"
fi
if [[ ! "${DATASET}" -ef "${REF_MV_ROOT}/data/sedan" || ! -d "${DATASET}/sparse/0" || ! -d "${DATASET}/images" ]]; then
  echo "Invalid Sedan dataset path: ${DATASET}" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=0
mkdir -p "${OUTPUT_ROOT}"
REF_MODEL_PATH="$(mktemp -d "${OUTPUT_ROOT}/$(date +%Y%m%d_%H%M%S)-ref_ori_r8_20k-XXXXXX")"

# 按官方 Sedan 配方训练无 GT Ref 20k。
"${REF_MV_PYTHON}" third_party/ref_gaussian/train.py \
  -s "${DATASET}" --eval -r 8 \
  --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
  --indirect_from_iter 10000 \
  --iterations 20000 --save_iterations 20000 \
  --experiment_name ref_ori_r8_20k --model_path "${REF_MODEL_PATH}"

# 用本次 Ref 20k 的训练视角生成三组共享的坐标范围。
"${REF_MV_PYTHON}" scripts/experiments/coord_bounds.py \
  -s "${DATASET}" --eval -r 8 -m "${REF_MODEL_PATH}" --ref_iteration 20000 \
  --percentiles 0.5 99.5 --output "${COORD_BOUNDS}"

COMMON=(
  -s "${DATASET}" --eval -r 8
  --volume_render_until_iter 0 --indirect_from_iter 10000
  --iterations 30000 --save_iterations 30000
  --joint_envmap_lr 0.001
  --joint_feature_source coord --coord_feature_dim 8 --coord_feature_lr 0.001
  --coord_bounds "${COORD_BOUNDS}" --gs_patch_lr 5e-5
  --neighbor_k 8 --num_views 2 --keep_ref_albedo
  --lambda_patch_residual 1
)

# 1. 加载本次无 GT Ref 20k，从第 20001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 0 --init_until_iter 0 \
  --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
  --experiment_name joint_start20k_noGT_nv2_r8_30k_coord8_keepRefAlbedo_residualReg1

# 2. 从头训练，前 3k 初始化，接着跑 Ref surfel，第 10001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 1 --init_until_iter 3000 --joint_after_iter 10000 \
  --experiment_name joint_start10k_noGT_nv2_r8_30k_coord8_keepRefAlbedo_residualReg1

# 3. 从头训练，前 3k 初始化，第 3001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 1 --init_until_iter 3000 \
  --experiment_name joint_start3k_noGT_nv2_r8_30k_coord8_keepRefAlbedo_residualReg1
