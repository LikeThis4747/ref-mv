# 常用实验命令速查

[脚本目录与追加规则](README.md) · 最近核对 2026-12-12

| 口头简称 | 实际路径 | 首次 Joint | 目标总步数 |
|---|---|---:|---:|
| 原版 Ref / Ref 20k | 独立 Ref，前 3k 初始化，不接 MVInverse | 无 | 20k |
| 20k / J20 | 载入同场景 Ref 20k 权重，再联合训练 10k | 20,001 | 30k |
| 10k / J10 | 从头初始化 3k，再跑 Ref Surfel 至 10k | 10,001 | 30k |
| 3k / J3 | 从头初始化 3k 后直接联合 | 3,001 | 30k |

单说“原版 Ref、20k、10k、3k”指上面四组。明确说“原版 Ref 跑到 30k”时按指定的总步数处理。J10、J3 不载入 Ref 权重，但当前 Coord 配方仍共用 Ref 20k 生成的坐标范围。

## 听到“和之前一样”时

1. 先按日期看近期同数据集、同目的的脚本。当天取最后一个相关实验块，必要时回看注释掉的旧命令、变量和 COMMON。旧脚本按块内日期和输出时间排序，迁移后的文件修改时间不可靠。
2. “上次实际跑的”再对照输出目录的 run_config.txt、cfg_args、日志和 checkpoint。计划中、已注释和已完成分开判断。
3. 核对场景、分辨率、初始权重、起点、GT 开关、坐标范围、邻居数、保留反照率、正则、学习率和总步数。新要求优先。下方示例只作速查，后续新脚本有变化时以对应实验为准。
4. 在当天脚本的实验说明中写明参考的脚本和组名、继承条件及改动。沿用配置时给新结果分配独立目录，不复用旧输出作为写入目标。

## 最近的场景配方

| 来源 | 数据路径（相对仓库根目录） | -r | 法线平滑 | 注意事项 |
|---|---|---:|---:|---|
| [Car · 12-11](run_car_experiments.sh) | data/car_outdoor_refgaussian_80views | 2 | 0.45 | 复用已有 Ref，bounds 在 Ref 目录。J20 命令已注释 |
| [Sedan · 12-12](run_sedan_experiments.sh) | data/ref_real/sedan | 8 | 默认 0 | 保留 ref_real 路径及检查，实验名用 r8。J10 中止，J3 未跑 |
| [Sofa 双球 · 12-09](run_sofa_experiments.sh) | data/sofa_outdoor_double_sphere_92views | 2 | 0.45 | 使用文件末尾 92 视角块，前面还有旧设置 |

## 四组命令 · Sofa 双球 r2 示例

以下按原脚本拆分，供复制到当日脚本。只选需要的组。若复用已有 Ref，直接设置其 REF_MODEL_PATH，跳过新建 Ref 目录和训练 Ref 的步骤。已有匹配的坐标文件时也跳过生成步骤。

### 共同环境与新 Ref 输出目录

```bash
# 从仓库根目录执行
source scripts/env.sh
SCENE=sofa_outdoor_double_sphere_92views
DATASET="${REF_MV_ROOT}/data/${SCENE}"
OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
COORD_BOUNDS="${OUTPUT_ROOT}/coord_bounds.json"

export CUDA_VISIBLE_DEVICES=0
mkdir -p "${OUTPUT_ROOT}"
REF_MODEL_PATH="$(mktemp -d "${OUTPUT_ROOT}/$(date +%Y%m%d_%H%M%S)-ref_ori_r2_20k-XXXXXX")"
```

### 原版 Ref

```bash
"${REF_MV_PYTHON}" third_party/ref_gaussian/train.py \
  -s "${DATASET}" --eval -r 2 \
  --initial 1 --init_until_iter 3000 --volume_render_until_iter 0 \
  --indirect_from_iter 10000 --lambda_normal_smooth 0.45 \
  --iterations 20000 --save_iterations 20000 \
  --experiment_name ref_ori_r2_20k --model_path "${REF_MODEL_PATH}"
```

### Joint 共用准备

仅在需要生成坐标范围时运行 coord_bounds.py。三组共用 COMMON。新 Ref 的 bounds 应使用独立路径，以免覆盖场景目录下的旧文件。

```bash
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
```

### 20k · J20

```bash
# 1. 加载本次无 GT Ref 20k，从第 20001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 0 --init_until_iter 0 \
  --ref_model_path "${REF_MODEL_PATH}" --ref_iteration 20000 \
  --experiment_name joint_start20k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1
```

### 10k · J10

```bash
# 2. 从头训练，前 3k 初始化，接着跑 Ref surfel，第 10001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 1 --init_until_iter 3000 --joint_after_iter 10000 \
  --experiment_name joint_start10k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1
```

### 3k · J3

```bash
# 3. 从头训练，前 3k 初始化，第 3001 步开始 Coord Joint。
"${REF_MV_PYTHON}" train.py "${COMMON[@]}" \
  --initial 1 --init_until_iter 3000 \
  --experiment_name joint_start3k_noGT_nv2_r2_30k_coord8_keepRefAlbedo_residualReg1
```

## Car 复用现有 Ref 的变量示例

替换上面的新 Ref 目录设置，先加载 scripts/env.sh。下方第一个位置参数可指定其他同场景 Ref 权重目录。

```bash
SCENE=car_outdoor_refgaussian_80views
DATASET="${REF_MV_ROOT}/data/${SCENE}"
OUTPUT_ROOT="${REF_MV_ROOT}/output/${SCENE}"
REF_MODEL_PATH="${1:-${OUTPUT_ROOT}/20261211_173524-ref_ori_r2_20k-hirsHi}"
COORD_BOUNDS="${REF_MODEL_PATH}/coord_bounds.json"
```
