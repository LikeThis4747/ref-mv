#!/usr/bin/env bash
# 2026-12-16 | 五个场景从新版漫反射 Ref 20k 接续 Joint，保留 Ref albedo。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_scene() {
  local dataset="${REF_MV_ROOT}/data/$1" scene="$2" resolution="$3"
  local output="${REF_MV_ROOT}/output/$2"
  local ref="${output}/$4" bounds="${output}/$5"
  shift 5
  "${REF_MV_PYTHON}" train.py -s "${dataset}" --eval -r "${resolution}" \
    --initial 0 --init_until_iter 0 --ref_model_path "${ref}" --ref_iteration 20000 \
    --volume_render_until_iter 0 --indirect_from_iter 10000 \
    --iterations 30000 --save_iterations 30000 --joint_envmap_lr 0.001 \
    --joint_feature_source coord --coord_feature_dim 8 --coord_feature_lr 0.001 \
    --coord_bounds "${bounds}" --gs_patch_lr 5e-5 \
    --neighbor_k 8 --num_views 2 --surfel_diffuse_albedo --keep_ref_albedo \
    --lambda_patch_residual 1.0 --lambda_patch_residual_end 0.05 \
    --patch_residual_decay_interval 2000 "$@" \
    --experiment_name "joint_start20000_noGT_nv2_r${resolution}_30k_coord8_keepRefAlbedo_albedoDiffuse_residual1to0.05_step2000"
}

run_scene car_outdoor_refgaussian_80views car_outdoor_refgaussian_80views 2 20261215_154139-ref_ori_r2_20k_albedoDiffuse-LtEWy2 20261211_173524-ref_ori_r2_20k-hirsHi/coord_bounds.json --lambda_normal_smooth 0.45
run_scene ref_real/sedan sedan 8 20261215_171346-ref_ori_r8_20k_albedoDiffuse-9aKjg3 coord_bounds.json
run_scene gardenspheres gardenspheres 8 20261215_185200-ref_ori_r8_20k_albedoDiffuse-xa7rJZ coord_bounds.json --lambda_normal_smooth 0.45
run_scene sofa_outdoor_double_sphere_92views sofa_outdoor_double_sphere_92views 2 20261215_202257-ref_ori_r2_20k_albedoDiffuse-0q5YL2 coord_bounds.json --lambda_normal_smooth 0.45
run_scene sofa_outdoor_environment_lighting_76views_sphere_albedo01 sofa_outdoor_environment_lighting_76views_sphere_albedo01 2 20261215_212442-ref_ori_r2_20k_albedoDiffuse-39syr2 coord_bounds.json --lambda_normal_smooth 0.45
