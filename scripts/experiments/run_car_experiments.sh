#!/usr/bin/env bash
# 历史脚本日期 2026-12-11（迁移前文件修改日，非每组实际运行日）
# 目的  比较联合起点
# 数据集  car_outdoor_refgaussian_80views
# 条件  r2，Coord8、双视角、保留 Ref A、残差权重 1。J10/J3 从头训练至 30k。J20 命令已注释。
# 输出核对  以实际运行目录、cfg_args 和日志为准。
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh

# 12.11 | Car 80 视角，三组无 GT Coord Joint，保留 Ref albedo。
SCENE=car_outdoor_refgaussian_80views
DATASET="${REF_MV_ROOT}/data/${SCENE}"
OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
REF_MODEL_PATH="${1:-${OUTPUT_ROOT}/20261211_173524-ref_ori_r2_20k-hirsHi}"
COORD_BOUNDS="${REF_MODEL_PATH}/coord_bounds.json"

export CUDA_VISIBLE_DEVICES=0
if [[ ! -s "${COORD_BOUNDS}" ]]; then
  CHECKPOINT="${REF_MODEL_PATH}/point_cloud/iteration_20000"
  for file in "${CHECKPOINT}"/{point_cloud.ply,point_cloud1.map,point_cloud2.map}; do
    if [[ ! -s "${file}" ]]; then
      echo "Missing Ref 20k file: ${file}" >&2
      exit 1
    fi
  done
  "${REF_MV_PYTHON}" scripts/experiments/coord_bounds.py \
    -s "${DATASET}" --eval -r 2 -m "${REF_MODEL_PATH}" --ref_iteration 20000 \
    --percentiles 0.5 99.5 --output "${COORD_BOUNDS}"
fi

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

# 已跑过 20k Joint，保留命令供参考。
# "${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
#   --initial 0 --init_until_iter 0 \
#   --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
#   --experiment_name joint_start20k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1

# 2. 从头训练，前 3k 初始化，接着跑 Ref surfel，第 10001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 1 --init_until_iter 3000 --joint_after_iter 10000 \
  --experiment_name joint_start10k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1

# 3. 从头训练，前 3k 初始化，第 3001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 1 --init_until_iter 3000 \
  --experiment_name joint_start3k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1
