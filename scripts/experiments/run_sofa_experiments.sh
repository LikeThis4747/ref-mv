#!/usr/bin/env bash
# 历史脚本日期 2026-12-09（迁移前文件修改日，非每组实际运行日）
# 目的  比较双球场景的联合起点
# 数据集  sofa_outdoor_double_sphere_92views
# 条件  r2，Ref 20k，J20/J10/J3 至 30k，Coord8，残差权重 1。前部含多日旧命令。
# 输出核对  以实际运行目录、cfg_args 和日志为准。
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

# 11.23 | 70 视角 Sofa rebuild，无 GT Ref 跑到 20k，另跑两组无 GT Joint。
# 两组 Joint 分别从第 3001 步进入联合训练和从 Ref 20k 接续。
# DATASET="/mnt/d/Blender43Data/sofa_outdoor_environment_lighting/output/sofa_outdoor_environment_lighting_70views_rebuild"
# OUTPUT_ROOT="${REF_MV_ROOT}/output/sofa_outdoor_environment_lighting_70views_rebuild"
#
# if [[ ! -s "${DATASET}/transforms_train.json" || ! -f "${DATASET}/transforms_test.json" || ! -s "${DATASET}/points3d.ply" || ! -d "${DATASET}/train" ]]; then
#   echo "Outdoor Sofa dataset is incomplete: ${DATASET}" >&2
#   exit 1
# fi
#
# mkdir -p "${OUTPUT_ROOT}"
# REF_MODEL_PATH="$(mktemp -d "${OUTPUT_ROOT}/$(date +%Y%m%d_%H%M%S)-ref_r2_20k-XXXXXX")"
# export CUDA_VISIBLE_DEVICES=0
#
# # 1. 无 GT Ref，保存本次的 20k checkpoint。
# "${REF_MV_PYTHON}" third_party/ref_gaussian/train.py \
#   -s "${DATASET}" --eval -r 2 \
#   --iterations 20000 --save_iterations 20000 \
#   --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
#   --indirect_from_iter 10000 --envmap_cubemap_lr 0.01 \
#   --experiment_name ref_r2_20k --model_path "${REF_MODEL_PATH}"
#
# if [[ ! -s "${REF_MODEL_PATH}/point_cloud/iteration_20000/point_cloud.ply" ]]; then
#   echo "Missing Ref 20k checkpoint: ${REF_MODEL_PATH}" >&2
#   exit 1
# fi
#
# # 2. 无 GT Joint，从第 3001 步开始联合训练。
# "${REF_MV_PYTHON}" train.py \
#   -s "${DATASET}" --eval -r 2 \
#   --iterations 30000 --save_iterations 30000 \
#   --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
#   --indirect_from_iter 10000 \
#   --envmap_cubemap_lr 0.01 --joint_envmap_lr 0.001 \
#   --gs_feature_dim 16 --gs_feature_lr 0.001 --gs_patch_lr 5e-5 \
#   --neighbor_k 8 --num_views 2 \
#   --experiment_name joint_start3k_nv2_r2_30k_gs16
#
# # 3. 无 GT Joint，加载本次第 1 组的 Ref 20k checkpoint。
# "${REF_MV_PYTHON}" train.py \
#   -s "${DATASET}" --eval -r 2 \
#   --initial 0 --init_until_iter 0 --volume_render_until_iter 0 \
#   --indirect_from_iter 10000 \
#   --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
#   --iterations 30000 --save_iterations 30000 \
#   --envmap_cubemap_lr 0.01 --joint_envmap_lr 0.001 \
#   --gs_feature_dim 16 --gs_feature_lr 0.001 --gs_patch_lr 5e-5 \
#   --neighbor_k 8 --num_views 2 \
#   --experiment_name joint_start20k_nv2_r2_30k_gs16

# 11.25 | 76 视角放大球场景，两个 Joint 各自从对应的 Ref Ori 20k 接续到 30k。
# SCENE=sofa_outdoor_environment_lighting_76views_sphere
# DATASET="${REF_MV_ROOT}/data/${SCENE}"
# OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
# REF_NO_GT="${OUTPUT_ROOT}/20261125_204117-ref_ori_r2_20k"
# REF_GT_NDM="${OUTPUT_ROOT}/20261125_213729-ref_ori_GT_NDM_r2_20k"
#
# for ref_path in "${REF_NO_GT}" "${REF_GT_NDM}"; do
#   if [[ ! -s "${ref_path}/point_cloud/iteration_20000/point_cloud.ply" ]]; then
#     echo "Missing Ref 20k checkpoint: ${ref_path}" >&2
#     exit 1
#   fi
# done
#
# export CUDA_VISIBLE_DEVICES=0
# COMMON=(
#   -s "${DATASET}" --eval -r 2
#   --ref_iteration 20000
#   --initial 0 --init_until_iter 0 --volume_render_until_iter 0
#   --iterations 30000 --save_iterations 30000
#   --indirect_from_iter 10000 --lambda_normal_smooth 0.45
#   --joint_envmap_lr 0.001
#   --gs_feature_dim 16 --gs_feature_lr 0.001 --gs_patch_lr 5e-5
#   --neighbor_k 8 --num_views 2
# )
#
# # 1. 加载无 GT Ref 20k，继续无 GT Joint 训练。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --ref_model_path "${REF_NO_GT}" \
#   --experiment_name joint_start20k_noGT_nv2_r2_30k_gs16
#
# # 2. 加载 GT NDM Ref 20k，继续使用 GT 法线、深度和金属度监督。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --ref_model_path "${REF_GT_NDM}" \
#   --use_gt_normal_loss --lambda_gt_normal 0.05 \
#   --use_gt_depth_loss --lambda_gt_depth 0.01 \
#   --use_gt_metallic_loss --lambda_gt_metallic 0.1 \
#   --experiment_name joint_start20k_GT_NDM_nv2_r2_30k_gs16

# 11.26 | 76 视角 Sofa albedo01，三组均为无 GT，训练分辨率为 -r 2。
# Ref 沿用官方 GardenSpheres 配方。Joint 沿用 Sofa 的双视角、16 维特征配置。
# SCENE=sofa_outdoor_environment_lighting_76views_sphere_albedo01
# DATASET="${REF_MV_ROOT}/data/${SCENE}"
# OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
#
# mkdir -p "${OUTPUT_ROOT}"
# REF_MODEL_PATH="$(mktemp -d "${OUTPUT_ROOT}/$(date +%Y%m%d_%H%M%S)-ref_ori_r2_20k-XXXXXX")"
# export CUDA_VISIBLE_DEVICES=0
#
# COMMON=(
#   -s "${DATASET}" --eval -r 2
#   --volume_render_until_iter 0 --indirect_from_iter 10000
#   --lambda_normal_smooth 0.45
# )
# JOINT=(
#   --iterations 30000 --save_iterations 30000
#   --joint_envmap_lr 0.001
#   --gs_feature_dim 16 --gs_feature_lr 0.001 --gs_patch_lr 5e-5
#   --neighbor_k 8 --num_views 2
# )
#
# 1. 无 GT Ref Ori，从头训练到 20k，保存供第 2 组使用。
# "${REF_MV_PYTHON}" third_party/ref_gaussian/train.py "${COMMON[@]}" \
#   --initial 1 --init_until_iter 3000 \
#   --iterations 20000 --save_iterations 20000 \
#   --experiment_name ref_ori_r2_20k --model_path "${REF_MODEL_PATH}"
#
# if [[ ! -s "${REF_MODEL_PATH}/point_cloud/iteration_20000/point_cloud.ply" ]]; then
#   echo "Missing Ref 20k checkpoint: ${REF_MODEL_PATH}" >&2
#   exit 1
# fi
#
# 2. 无 GT Joint，加载本次 Ref Ori 20k，训练到 30k。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" "${JOINT[@]}" \
#   --initial 0 --init_until_iter 0 \
#   --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
#   --experiment_name joint_start20k_noGT_nv2_r2_30k_gs16
#
# 3. 无 GT Joint，从数据集点云初始化，3001 步开始联合训练，到 30k。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" "${JOINT[@]}" \
#   --initial 1 --init_until_iter 3000 \
#   --experiment_name joint_start3k_noGT_nv2_r2_30k_gs16

# 11.30 | Sofa albedo01，复用 keepRefAlbedo 两组配置，加入 GT 法线和深度监督。
# SCENE=sofa_outdoor_environment_lighting_76views_sphere_albedo01
# DATASET="${REF_MV_ROOT}/data/${SCENE}"
# REF_MODEL_PATH="${REF_MV_ROOT}/output/${SCENE}/20261126_210705-ref_ori_r2_20k-6atHif"
#
# if [[ ! -s "${REF_MODEL_PATH}/point_cloud/iteration_20000/point_cloud.ply" ]]; then
#   echo "Missing Ref 20k checkpoint: ${REF_MODEL_PATH}" >&2
#   exit 1
# fi
#
# export CUDA_VISIBLE_DEVICES=0
# COMMON=(
#   -s "${DATASET}" --eval -r 2
#   --volume_render_until_iter 0 --indirect_from_iter 10000
#   --iterations 30000 --save_iterations 30000
#   --lambda_normal_smooth 0.45 --joint_envmap_lr 0.001
#   --gs_feature_dim 16 --gs_feature_lr 0.001 --gs_patch_lr 5e-5
#   --neighbor_k 8 --num_views 2 --keep_ref_albedo
#   --use_gt_normal_loss --lambda_gt_normal 0.05
#   --use_gt_depth_loss --lambda_gt_depth 0.01
# )
#
# 1. 加载同一个无 GT Ref 20k，Joint 阶段加入 GT N/D，训练到 30k。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 0 --init_until_iter 0 \
#   --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
#   --experiment_name joint_start20k_GT_ND_nv2_r2_30k_gs16_keepRefAlbedo
#
# 2. 从数据集点云初始化，第 3001 步开始 Joint 和 GT N/D 监督，训练到 30k。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 1 --init_until_iter 3000 \
#   --experiment_name joint_start3k_GT_ND_nv2_r2_30k_gs16_keepRefAlbedo

# 12.04 | Sofa albedo01，补跑 10k 和 3k 两组 Coord Feature 16 维实验，均为无 GT，保留 Ref albedo。
# 与已跑过的 20k 组共用无 GT Ref 20k 的可见表面坐标范围。
# SCENE=sofa_outdoor_environment_lighting_76views_sphere_albedo01
# DATASET="${REF_MV_ROOT}/data/${SCENE}"
# OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
# COORD_BOUNDS="${OUTPUT_ROOT}/coord_bounds.json"
#
# if [[ ! -s "${COORD_BOUNDS}" ]]; then
#   echo "Missing coordinate bounds: ${COORD_BOUNDS}" >&2
#   exit 1
# fi
#
# export CUDA_VISIBLE_DEVICES=0
# COMMON=(
#   -s "${DATASET}" --eval -r 2
#   --volume_render_until_iter 0 --indirect_from_iter 10000
#   --iterations 30000 --save_iterations 30000
#   --lambda_normal_smooth 0.45 --joint_envmap_lr 0.001
#   --joint_feature_source coord --coord_feature_dim 16 --coord_feature_lr 0.001
#   --coord_bounds "${COORD_BOUNDS}" --gs_patch_lr 5e-5
#   --neighbor_k 8 --num_views 2 --keep_ref_albedo
# )
#
# 已单独跑过的 20k 组。
# REF_MODEL_PATH="${OUTPUT_ROOT}/20261126_210705-ref_ori_r2_20k-6atHif"
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 0 --init_until_iter 0 \
#   --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
#   --experiment_name joint_start20k_noGT_nv2_r2_30k_coord16_keepRefAlbedo
#
# 2. 从头训练，前 3k 初始化，接着跑 Ref surfel，第 10001 步开始 Coord Joint。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 1 --init_until_iter 3000 --joint_after_iter 10000 \
#   --experiment_name joint_start10k_noGT_nv2_r2_30k_coord16_keepRefAlbedo
#
# 3. 从头训练，前 3k 初始化，第 3001 步开始 Coord Joint。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 1 --init_until_iter 3000 \
#   --experiment_name joint_start3k_noGT_nv2_r2_30k_coord16_keepRefAlbedo

# 12.04 | Sofa albedo01，8 维 Coord Feature 对照，三组均为无 GT，保留 Ref albedo。
# SCENE=sofa_outdoor_environment_lighting_76views_sphere_albedo01
# DATASET="${REF_MV_ROOT}/data/${SCENE}"
# OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
# COORD_BOUNDS="${OUTPUT_ROOT}/coord_bounds.json"
# REF_MODEL_PATH="${OUTPUT_ROOT}/20261126_210705-ref_ori_r2_20k-6atHif"
#
# if [[ ! -s "${COORD_BOUNDS}" ]]; then
#   echo "Missing coordinate bounds: ${COORD_BOUNDS}" >&2
#   exit 1
# fi
#
# export CUDA_VISIBLE_DEVICES=0
# COMMON=(
#   -s "${DATASET}" --eval -r 2
#   --volume_render_until_iter 0 --indirect_from_iter 10000
#   --iterations 30000 --save_iterations 30000
#   --lambda_normal_smooth 0.45 --joint_envmap_lr 0.001
#   --joint_feature_source coord --coord_feature_dim 8 --coord_feature_lr 0.001
#   --coord_bounds "${COORD_BOUNDS}" --gs_patch_lr 5e-5
#   --neighbor_k 8 --num_views 2 --keep_ref_albedo
#   --lambda_patch_residual 1.5
# )
#
# 1. 加载已有无 GT Ref 20k，从第 20001 步开始 Coord Joint。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 0 --init_until_iter 0 \
#   --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
#   --experiment_name joint_start20k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1.5
#
# 2. 从头训练，前 3k 初始化，接着跑 Ref surfel，第 10001 步开始 Coord Joint。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 1 --init_until_iter 3000 --joint_after_iter 10000 \
#   --experiment_name joint_start10k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1.5
#
# 3. 从头训练，前 3k 初始化，第 3001 步开始 Coord Joint。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 1 --init_until_iter 3000 \
#   --experiment_name joint_start3k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1.5

# 12.09 | Sofa 双球 92 视角，无 GT Ref 20k 与三组 Coord Joint，均为 -r 2。
SCENE=sofa_outdoor_double_sphere_92views
DATASET="${REF_MV_ROOT}/data/${SCENE}"
OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
COORD_BOUNDS="${OUTPUT_ROOT}/coord_bounds.json"

export CUDA_VISIBLE_DEVICES=0
mkdir -p "${OUTPUT_ROOT}"
REF_MODEL_PATH="$(mktemp -d "${OUTPUT_ROOT}/$(date +%Y%m%d_%H%M%S)-ref_ori_r2_20k-XXXXXX")"

# 先按官方 GardenSpheres 配方训练无 GT Ref，分辨率使用 Sofa 的 -r 2。
"${REF_MV_PYTHON}" third_party/ref_gaussian/train.py \
  -s "${DATASET}" --eval -r 2 \
  --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
  --indirect_from_iter 10000 --lambda_normal_smooth 0.45 \
  --iterations 20000 --save_iterations 20000 \
  --experiment_name ref_ori_r2_20k --model_path "${REF_MODEL_PATH}"

# 用本次 Ref 20k 的训练视角生成三组共享的坐标范围。
"${REF_MV_PYTHON}" scripts/experiments/coord_bounds.py \
  -s "${DATASET}" --eval -r 2 -m "${REF_MODEL_PATH}" --ref_iteration 20000 \
  --percentiles 0.5 99.5 --output "${COORD_BOUNDS}"

COMMON=(
  -s "${DATASET}" --eval -r 2
  --volume_render_until_iter 0 --indirect_from_iter 10000
  --iterations 30000 --save_iterations 30000
  --lambda_normal_smooth 0.45 --joint_envmap_lr 0.001
  --joint_feature_source coord --coord_feature_dim 8 --coord_feature_lr 0.001
  --coord_bounds "${COORD_BOUNDS}" --gs_patch_lr 5e-5
  --neighbor_k 8 --num_views 2 --keep_ref_albedo
  --lambda_patch_residual 1
)

# 1. 加载本次无 GT Ref 20k，从第 20001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 0 --init_until_iter 0 \
  --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
  --experiment_name joint_start20k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1

# 2. 从头训练，前 3k 初始化，接着跑 Ref surfel，第 10001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 1 --init_until_iter 3000 --joint_after_iter 10000 \
  --experiment_name joint_start10k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1

# 3. 从头训练，前 3k 初始化，第 3001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 1 --init_until_iter 3000 \
  --experiment_name joint_start3k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1
