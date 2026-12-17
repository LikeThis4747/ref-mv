#!/usr/bin/env bash
# 2026-12-15 | 四个场景各跑新版漫反射 Ref 20k，再接续完整 AMR Joint。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# 已完成的 Car 实验。
# DATASET="${REF_MV_ROOT}/data/car_outdoor_refgaussian_80views"
# OUTPUT_ROOT="${REF_MV_ROOT}/output/car_outdoor_refgaussian_80views"
# mkdir -p "${OUTPUT_ROOT}"
# REF="$(mktemp -d "${OUTPUT_ROOT}/$(date +%Y%m%d_%H%M%S)-ref_ori_r2_20k_albedoDiffuse-XXXXXX")"
#
# "${REF_MV_PYTHON}" third_party/ref_gaussian/train.py \
#   -s "${DATASET}" --eval -r 2 \
#   --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
#   --indirect_from_iter 10000 --lambda_normal_smooth 0.45 \
#   --iterations 20000 --save_iterations 20000 \
#   --surfel_diffuse_albedo \
#   --experiment_name ref_ori_r2_20k_albedoDiffuse --model_path "${REF}"
#
# # 加载本次 Ref 20k，完整替换 AMR，接续到 30k。
# "${REF_MV_PYTHON}" train.py -s "${DATASET}" --eval -r 2 \
#   --initial 0 --init_until_iter 0 --ref_model_path "${REF}" --ref_iteration 20000 \
#   --volume_render_until_iter 0 --indirect_from_iter 10000 --lambda_normal_smooth 0.45 \
#   --iterations 30000 --save_iterations 30000 --joint_envmap_lr 0.001 \
#   --joint_feature_source coord --coord_feature_dim 8 --coord_feature_lr 0.001 \
#   --coord_bounds "${OUTPUT_ROOT}/20261211_173524-ref_ori_r2_20k-hirsHi/coord_bounds.json" --gs_patch_lr 5e-5 \
#   --neighbor_k 8 --num_views 2 --surfel_diffuse_albedo \
#   --lambda_patch_residual 1.0 --lambda_patch_residual_end 0.05 \
#   --patch_residual_decay_interval 2000 \
#   --experiment_name joint_car_start20000_noGT_nv2_r2_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000

# 每个场景先新训 Ref 20k，再加载本次 checkpoint 做完整 AMR Joint。
# 坐标范围沿用各场景现有对照实验的固定范围。
run_scene() {
  local dataset_path="$1" scene="$2" resolution="$3"
  shift 3
  local dataset="${REF_MV_ROOT}/data/${dataset_path}"
  local output="${REF_MV_ROOT}/output/${scene}"
  local bounds="${output}/coord_bounds.json"
  local ref
  ref="$(mktemp -d "${output}/$(date +%Y%m%d_%H%M%S)-ref_ori_r${resolution}_20k_albedoDiffuse-XXXXXX")"

  "${REF_MV_PYTHON}" third_party/ref_gaussian/train.py \
    -s "${dataset}" --eval -r "${resolution}" \
    --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
    --indirect_from_iter 10000 --iterations 20000 --save_iterations 20000 \
    --surfel_diffuse_albedo "$@" \
    --experiment_name "ref_ori_r${resolution}_20k_albedoDiffuse" --model_path "${ref}"

  "${REF_MV_PYTHON}" train.py -s "${dataset}" --eval -r "${resolution}" \
    --initial 0 --init_until_iter 0 --ref_model_path "${ref}" --ref_iteration 20000 \
    --volume_render_until_iter 0 --indirect_from_iter 10000 \
    --iterations 30000 --save_iterations 30000 --joint_envmap_lr 0.001 \
    --joint_feature_source coord --coord_feature_dim 8 --coord_feature_lr 0.001 \
    --coord_bounds "${bounds}" --gs_patch_lr 5e-5 \
    --neighbor_k 8 --num_views 2 --surfel_diffuse_albedo \
    --lambda_patch_residual 1.0 --lambda_patch_residual_end 0.05 \
    --patch_residual_decay_interval 2000 "$@" \
    --experiment_name "joint_start20000_noGT_nv2_r${resolution}_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000"
}

run_scene ref_real/sedan sedan 8
run_scene gardenspheres gardenspheres 8 --lambda_normal_smooth 0.45
run_scene sofa_outdoor_double_sphere_92views sofa_outdoor_double_sphere_92views 2 --lambda_normal_smooth 0.45
run_scene sofa_outdoor_environment_lighting_76views_sphere_albedo01 sofa_outdoor_environment_lighting_76views_sphere_albedo01 2 --lambda_normal_smooth 0.45
