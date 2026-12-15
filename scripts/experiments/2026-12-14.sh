#!/usr/bin/env bash
# 2026-12-14：追加 Coord8 Joint 阶梯正则衰减，目标 1.0 -> 0.05。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# 以下为已完成的 MV loss 0.5 队列，五组均有 iteration_30000 输出：
# Car: 20261214_143222 / 150859 / 162321；Sedan: 20261214_175225；Sofa: 20261214_183639。
# #!/usr/bin/env bash
# # 2026-12-14 MV loss：冻结 MVInverse，只监督 M、R；不使用材质 GT。
# # M、R 权重各 0.5；对照 2026-12-12 脚本的 0.1 实验。
# # 参考 Car、Sedan、Sofa 历史脚本；主仓库 6c5fb4f，Ref 34682b9。
# # 目标 30k，仅在 30k 保存；中断前未保存的进度无法保证恢复。
# # 视角 2、邻居 8；评估留待训练后按场景测试视角执行。
# set -euo pipefail
# cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# source scripts/env.sh
# export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
#
# # 20k 从已有 Ref 权重接续；10k、3k 从头训练，分别在指定步数后启用 MV loss。
# run_mv() {
#   local scene="$1" start="$2" dataset ref resolution f
#   local -a extra=() init=()
#   case "$scene" in
#     car)
#       dataset="${REF_MV_ROOT}/data/car_outdoor_refgaussian_80views"
#       ref="${REF_MV_ROOT}/output/car_outdoor_refgaussian_80views/20261211_173524-ref_ori_r2_20k-hirsHi"
#       resolution=2; extra=(--lambda_normal_smooth 0.45) ;;
#     sedan)
#       dataset="${REF_MV_ROOT}/data/ref_real/sedan"
#       ref="${REF_MV_ROOT}/output/sedan/20261212_162300-ref_ori_r8_20k-nMsPu0"
#       resolution=8 ;;
#     sofa)
#       dataset="${REF_MV_ROOT}/data/sofa_outdoor_double_sphere_92views"
#       ref="${REF_MV_ROOT}/output/sofa_outdoor_double_sphere_92views/20261209_160038-ref_ori_r2_20k-SQJGqQ"
#       resolution=2; extra=(--lambda_normal_smooth 0.45) ;;
#     *) echo "未知场景: $scene" >&2; return 1 ;;
#   esac
#   [[ -d "$dataset" ]] || { echo "缺少数据集: $dataset" >&2; return 1; }
#   if [[ "$scene" == sedan ]]; then
#     [[ "$dataset" -ef "${REF_MV_ROOT}/data/sedan" && -d "$dataset/sparse/0" && -d "$dataset/images" ]] || { echo "Sedan 数据路径不完整: $dataset" >&2; return 1; }
#   fi
#   case "$start" in
#     20000)
#       for f in point_cloud.ply point_cloud1.map point_cloud2.map; do
#         [[ -s "$ref/point_cloud/iteration_20000/$f" ]] || { echo "缺少 Ref 文件: $ref/point_cloud/iteration_20000/$f" >&2; return 1; }
#       done
#       init=(--initial 0 --init_until_iter 0 --ref_model_path "$ref" --ref_iteration 20000) ;;
#     10000|3000) init=(--initial 1 --init_until_iter 3000) ;;
#     *) echo "未知起点: $start" >&2; return 1 ;;
#   esac
#   echo "开始 $scene，起点 $start；主仓库 $(git rev-parse HEAD)，Ref $(git -C third_party/ref_gaussian rev-parse HEAD)"
#   git status --short
#   git -C third_party/ref_gaussian status --short
#   "${REF_MV_PYTHON}" train.py -s "$dataset" --eval -r "$resolution" \
#     --volume_render_until_iter 0 --indirect_from_iter 10000 \
#     --iterations 30000 --save_iterations 30000 \
#     --neighbor_k 8 --num_views 2 --lambda_mv_albedo 0 \
#     --lambda_mv_metallic 0.5 --lambda_mv_roughness 0.5 \
#     --mv_loss_after_iter "$start" "${extra[@]}" "${init[@]}" \
#     --experiment_name "mv_loss_${scene}_start${start}_MR0.5_noGT_r${resolution}_30k"
# }
#
# # Car 先完成 20k、10k、3k。
# run_mv car 20000
# run_mv car 10000
# run_mv car 3000
# # Sedan 与 Sofa：各跑 20k。
# run_mv sedan 20000
# run_mv sofa 20000
#

# 新组：Car 20k、10k、3k，Sedan 20k，Sofa 双球 20k；计划，尚未运行。
# 对照各场景历史 Coord8 Joint 固定正则 1；使用相同 Ref 和坐标范围。
# 权重按 Joint 开始后的 2000 步阶梯下降，最后一阶为 0.05。
# Joint 使用 MVInverse 预测材质，保留 Ref albedo；不启用 MV loss 或材质 GT。
# 主仓库 0393cf1；实际主仓库与 Ref 子模块版本和 dirty 状态运行时显示。
# 每组总步数 30000，只在 30000 保存；视角 2，邻居 8，GPU 默认 0。
# 评估留待训练后，输出自动分配到对应场景的新目录。
run_coord_decay() {
  local scene="$1" start="$2" dataset ref bounds resolution f
  local -a extra=() init=()
  case "$scene" in
    car)
      dataset="${REF_MV_ROOT}/data/car_outdoor_refgaussian_80views"
      ref="${REF_MV_ROOT}/output/car_outdoor_refgaussian_80views/20261211_173524-ref_ori_r2_20k-hirsHi"
      bounds="$ref/coord_bounds.json"; resolution=2; extra=(--lambda_normal_smooth 0.45) ;;
    sedan)
      dataset="${REF_MV_ROOT}/data/ref_real/sedan"
      ref="${REF_MV_ROOT}/output/sedan/20261212_162300-ref_ori_r8_20k-nMsPu0"
      bounds="${REF_MV_ROOT}/output/sedan/coord_bounds.json"; resolution=8 ;;
    sofa)
      dataset="${REF_MV_ROOT}/data/sofa_outdoor_double_sphere_92views"
      ref="${REF_MV_ROOT}/output/sofa_outdoor_double_sphere_92views/20261209_160038-ref_ori_r2_20k-SQJGqQ"
      bounds="${REF_MV_ROOT}/output/sofa_outdoor_double_sphere_92views/coord_bounds.json"
      resolution=2; extra=(--lambda_normal_smooth 0.45) ;;
    *) echo "未知场景: $scene" >&2; return 1 ;;
  esac
  [[ -d "$dataset" && -s "$bounds" ]] || { echo "缺少数据集或坐标范围: $dataset $bounds" >&2; return 1; }
  if [[ "$scene" == sedan ]]; then
    [[ "$dataset" -ef "${REF_MV_ROOT}/data/sedan" && -d "$dataset/sparse/0" && -d "$dataset/images" ]] || { echo "Sedan 数据路径不完整: $dataset" >&2; return 1; }
  fi
  case "$start" in
    20000)
      for f in point_cloud.ply point_cloud1.map point_cloud2.map; do
        [[ -s "$ref/point_cloud/iteration_20000/$f" ]] || { echo "缺少 Ref 文件: $ref/point_cloud/iteration_20000/$f" >&2; return 1; }
      done
      init=(--initial 0 --init_until_iter 0 --ref_model_path "$ref" --ref_iteration 20000) ;;
    10000) init=(--initial 1 --init_until_iter 3000 --joint_after_iter 10000) ;;
    3000) init=(--initial 1 --init_until_iter 3000) ;;
    *) echo "未知起点: $start" >&2; return 1 ;;
  esac
  echo "开始 $scene，起点 $start；主仓库 $(git rev-parse HEAD)，Ref $(git -C third_party/ref_gaussian rev-parse HEAD)"
  git status --short
  git -C third_party/ref_gaussian status --short
  "${REF_MV_PYTHON}" train.py -s "$dataset" --eval -r "$resolution" \
    --volume_render_until_iter 0 --indirect_from_iter 10000 \
    --iterations 30000 --save_iterations 30000 --joint_envmap_lr 0.001 \
    --joint_feature_source coord --coord_feature_dim 8 --coord_feature_lr 0.001 \
    --coord_bounds "$bounds" --gs_patch_lr 5e-5 --neighbor_k 8 --num_views 2 \
    --keep_ref_albedo --lambda_patch_residual 1.0 --lambda_patch_residual_end 0.05 \
    --patch_residual_decay_interval 2000 "${extra[@]}" "${init[@]}" \
    --experiment_name "joint_${scene}_start${start}_coord8_keepRefAlbedo_residual1to0.05_step2000_r${resolution}_30k"
}

# Car 三组，随后 Sedan 和 Sofa 的 20k。
run_coord_decay car 20000
run_coord_decay car 10000
run_coord_decay car 3000
run_coord_decay sedan 20000
run_coord_decay sofa 20000
