#!/usr/bin/env bash
# 历史脚本日期 2026-12-09（迁移前文件修改日，非每组实际运行日）
# 目的  比较联合起点
# 数据集  gardenspheres
# 条件  r8，复用 Ref 20k，比较 J20/J10/J3，目标 30k。
# 输出核对  以实际运行目录、cfg_args 和日志为准。
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

DATASET="${REF_MV_ROOT}/data/gardenspheres"
OUTPUT_ROOT="${REF_MV_ROOT}/output/gardenspheres"

if [[ ! -d "${DATASET}/images" || ! -d "${DATASET}/sparse/0" ]]; then
  echo "GardenSpheres COLMAP dataset is incomplete: ${DATASET}" >&2
  exit 1
fi

REF_MODEL_PATH="${OUTPUT_ROOT}/20261122_044354-ref_r8_20k-RN6yKY"
export CUDA_VISIBLE_DEVICES=0

# 1. 已完成的无 GT Ref 20k，保留命令供参考。
# "${REF_MV_PYTHON}" third_party/ref_gaussian/train.py \
#   -s "${DATASET}" --eval -r 8 \
#   --iterations 20000 --save_iterations 20000 \
#   --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
#   --indirect_from_iter 10000 --envmap_cubemap_lr 0.01 \
#   --experiment_name ref_r8_20k --model_path "<新的 Ref 输出目录>"

if [[ ! -s "${REF_MODEL_PATH}/point_cloud/iteration_20000/point_cloud.ply" ]]; then
  echo "Missing Ref 20k checkpoint: ${REF_MODEL_PATH}" >&2
  exit 1
fi

# 2. 无 GT Joint，从第 3001 步开始联合训练。
# "${REF_MV_PYTHON}" train.py \
#   -s "${DATASET}" --eval -r 8 \
#   --iterations 30000 --save_iterations 30000 \
#   --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
#   --indirect_from_iter 10000 \
#   --envmap_cubemap_lr 0.01 --joint_envmap_lr 0.001 \
#   --gs_feature_dim 8 --gs_feature_lr 0.001 --gs_patch_lr 5e-5 \
#   --neighbor_k 8 --num_views 2 \
#   --experiment_name joint_start3k_nv2_r8_30k_gs8
#
# 3. 无 GT Joint，加载已完成的 Ref 20k checkpoint。
# "${REF_MV_PYTHON}" train.py \
#   -s "${DATASET}" --eval -r 8 \
#   --initial 0 --init_until_iter 0 --volume_render_until_iter 0 \
#   --indirect_from_iter 10000 \
#   --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
#   --iterations 30000 --save_iterations 30000 \
#   --envmap_cubemap_lr 0.01 --joint_envmap_lr 0.001 \
#   --gs_feature_dim 8 --gs_feature_lr 0.001 --gs_patch_lr 5e-5 \
#   --neighbor_k 8 --num_views 2 \
#   --experiment_name joint_start20k_nv2_r8_30k_gs8

# 12.09 | GardenSpheres 无 GT，8 维 Coord Feature，保留 Ref albedo，残差正则权重为 1。
# 沿用 GardenSpheres 的 -r 8 和已有 Ref 20k，依次跑 20k、10k、3k 三组。
COORD_BOUNDS="${OUTPUT_ROOT}/coord_bounds.json"
if [[ ! -s "${COORD_BOUNDS}" ]]; then
  echo "Missing coordinate bounds: ${COORD_BOUNDS}" >&2
  exit 1
fi

COMMON=(
  -s "${DATASET}" --eval -r 8
  --volume_render_until_iter 0 --indirect_from_iter 10000
  --iterations 30000 --save_iterations 30000
  --lambda_normal_smooth 0.45 --joint_envmap_lr 0.001
  --joint_feature_source coord --coord_feature_dim 8 --coord_feature_lr 0.001
  --coord_bounds "${COORD_BOUNDS}" --gs_patch_lr 5e-5
  --neighbor_k 8 --num_views 2 --keep_ref_albedo
  --lambda_patch_residual 1
)

# 1. 加载无 GT Ref 20k，从第 20001 步开始 Coord Joint。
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
