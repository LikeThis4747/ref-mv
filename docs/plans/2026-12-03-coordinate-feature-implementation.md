# Coord feature 首轮拟实现方案

日期：2026-12-03
状态：已实现，完成短程验证

承接[三维坐标条件特征首轮方案](2026-12-03-coordinate-conditioned-mvinverse-first-pass.md)。这次只新增一种 MVInverse 条件特征来源。原有 Ref-Gaussian 初始化、深度计算、渲染、增密和损失继续走现有路径。

## 1. 训练入口与初始化

```bash
--joint_feature_source coord \
--coord_feature_dim 16 \
--coord_feature_lr 0.001
```

- `--joint_feature_source` 接受 `gs` 和 `coord`，默认 `gs`。旧命令继续走旧模式。
- `--coord_feature_dim` 控制 MLP 输出维度和 patch projection 输入通道。默认 16，8 等其他维度可通过参数指定。原来 `gs_feature_dim` 的 CUDA 通道限制仍用于 GS 模式。坐标模式的输出通道不经过 CUDA 特征光栅化。
- `--coord_bounds` 指定固定坐标范围 JSON。新实验省略该参数时读取数据目录的 `coord_bounds.json`，从 Coord checkpoint 接续时用其中保存的范围。
- `--coord_feature_lr` 给坐标 MLP 的参数组使用，首轮默认 0.001，作为试验起点。现有 `--gs_patch_lr` 仍控制 patch projection。记录实际生效的特征来源、维数和学习率。
- 在现有 `initialize_joint()` 时机创建两种模式各自需要的参数。坐标模式创建 `RefMVModel.coord_mlp`，跳过 `gaussians.initialize_gs_feature()`，因此 Gaussian 上没有新增特征参数。继续用现有的 Joint optimizer，把坐标 MLP 和 patch projection 分成两个参数组。
- 保留 `--keep_ref_albedo`、所有现有 GT loss 开关、Joint 起点和环境图学习率的处理。材质替换、损失与现有实验一致。

## 2. 坐标 MLP 定义

位置编码沿用 FIPT 发光分支的公式。保留原始三维坐标，再加十组正弦与余弦，共 `3 + 6×10 = 63` 维。隐藏层采用已讨论的两层、每层 64 个单元和 ReLU，尺寸参考 FIPT 的 BRDF 分支。此处的输出是 `D` 维条件特征，末层采用线性输出。

```python
D = args.coord_feature_dim
coord_mlp = nn.Sequential(
    nn.Linear(63, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, D),
)
nn.init.zeros_(coord_mlp[-1].weight)
nn.init.zeros_(coord_mlp[-1].bias)

def encode_position(xyz):  # [Q, 3]，归一化后的世界坐标
    encoded = [xyz]
    for level in range(10):
        angle = (2 ** level) * math.pi * xyz
        encoded.extend((torch.sin(angle), torch.cos(angle)))
    return torch.cat(encoded, dim=-1)  # [Q, 63]

coord_feature = coord_mlp(encode_position(xyz))  # [Q, D]
```

只把输出层置零。首个 Joint 前向时，条件特征和 patch 残差为零，MVInverse 此时接收原图像 token。第一步 MLP 输出层可以有梯度，隐藏层的梯度在输出层权重更新后检查。Patch projection 保留当前的初始化和无 bias 设置。坐标 MLP 参数量为 `8,256 + 65D`。

[FIPT 位置编码](https://github.com/lwwu2/fipt/blob/main/model/mlps.py) · [FIPT BRDF 网络配置](https://github.com/lwwu2/fipt/blob/main/model/brdf.py)

## 3. 前向接入

在 `RefMVModel.forward` 中，只在获得每视角的 `feature_map` 时分支。两条路径都使用现有的 `feature_maps`、`gs_patch_embed`、MVInverse 调用及渲染输出结构。以下伪代码省去了参数与循环细节：

```python
if feature_source == "gs":
    raster = rasterize_surfel(..., gaussian_feature=gaussians.get_gs_feature)
    feature_map = raster["gs_feature"]                       # [D,H,W]
else:
    raster = rasterize_surfel(...)                          # 一次 rasterization
    regularizations = compute_2dgs_normal_and_regularizations(
        raster["allmap"], camera, pipe
    )
    raster["regularizations"] = regularizations             # 保留原张量和梯度
    with torch.no_grad():
        depth = regularizations["surf_depth"].detach()      # 只给坐标查询使用
        alpha = regularizations["render_alpha"]
        world = depths_to_points(camera, depth)              # [H*W,3]
        valid = (isfinite(depth) & (depth > 0) & (alpha > 0)).flatten()
        xyz = normalize_world(world[valid], scene_bounds)    # [Q,3]
    coord_feature = coord_mlp(encode_position(xyz))          # [Q,D]
    flat = scatter_into_zeros(coord_feature, valid, H * W)   # [H*W,D]
    feature_map = flat.reshape(H, W, D).permute(2, 0, 1)     # [D,H,W]
feature_maps.append(feature_map)

# 两种来源共同使用现有下游
features = torch.stack(feature_maps)                       # [V,D,H,W]
tokens = gs_patch_embed(features)                          # [V,1024,H/14,W/14]
residual = tokens.flatten(2).transpose(1, 2).unsqueeze(0)  # [1,V,P,1024]
material = mvinverse(images, hidden_patch_residual=residual)

# coord 模式从同一份 raster 着色，复用已算好的 regularizations
render = shade_surfel(..., rasterized=raster, material_maps=material_for_view)
```

坐标模式每个视角只执行一次 rasterization，并调用一次原有的 `compute_2dgs_normal_and_regularizations`。计算结果放进现有字典。 `shade_surfel` 若收到该字段就直接读，否则沿用原有计算路径。GS 模式保留现有的两次渲染或复用逻辑。

计算字典里的深度和法线时保留梯度，供 `shade_surfel`、RGB loss 和 GT N/D 使用。只有新增分支读取分离后的深度。跳过无效点只影响新增条件图，原 RGB 和 loss 照常处理。若一个视角没有可用点，该视角的条件图为零。

### 场景坐标范围

参考 FIPT 用可见表面点定范围的做法。Sofa albedo01 使用同一个无 GT Ref 20k，在训练相机上渲染深度，按训练相同的相机和深度约定反投影。对有效点统计各坐标轴的最小值、最大值和分位数，用分位数选归一化范围，避免少量错误深度决定坐标尺度。Sofa 首轮按每轴 0.5% 和 99.5% 分位数取范围。统计了无 GT Ref 20k 的 76 个训练视角，共 16,758,000 个有效表面点。结果保存在该场景的输出目录 `coord_bounds.json`，文件中同时记录 checkpoint 和各轴分位数。

同一数据集的 3k、10k、20k 实验读取同一套范围，开始训练后保持固定，并随 Coord checkpoint 保存。训练本身沿用各自的初始化。范围只用于 MLP 输入归一化，超出范围的有效点仍按同一公式查询。

[FIPT 可见表面范围统计](https://github.com/lwwu2/fipt/blob/main/bake_shading.py)

## 4. 保存、加载和可视化

- 继续使用 `joint.pt`。旧文件缺少来源字段时按 `gs` 处理，沿用 `gaussian_feature` 和 Gaussian 数量检查。新文件记录 `feature_source="coord"`、`coord_mlp` 权重、场景归一化范围和 `feature_dim`，共用现有的 `iteration` 和 `gs_patch_embed` 字段。续训检查来源、维度和对应的 Ref 迭代；从只有 Ref 权重的 checkpoint 开始时创建新 MLP。延续现有 checkpoint 的恢复范围，首轮只恢复网络权重和所需坐标配置。
- 材质预览重新着色用的 rasterization 去掉对 `get_gs_feature` 的依赖，特征格仍从 `joint_output["feature_maps"]` 读取。沿用一维显示、多维留空的规则，按来源使用 GS Feature 或 Coord Feature 标题。保留现有材质对比、GT 预览和环境贴图输出。

## 5. 修改范围与验收

| 文件 | 预计改动 |
| --- | --- |
| `train.py` | 参数、日志及向 Joint 传参 |
| `ref_mv/joint.py` | 位置编码、MLP 初始化及优化器、特征来源、保存和加载 |
| `third_party/ref_gaussian/train.py` | 透传 Joint 参数和材质预览适配 |
| `third_party/ref_gaussian/gaussian_renderer/__init__.py` | `shade_surfel` 复用调用方传入的几何结果，原来的计算作为默认路径 |
| `scripts/experiments/coord_bounds.py` | 从固定 Ref checkpoint 统计坐标范围 |
| `scripts/visualize/material_compare.py` | 独立预览按 checkpoint 的实验配置读取来源和维度 |

训练接入涉及前四个文件，后两个文件分别用于坐标统计和独立预览。首轮验收：

1. 旧命令仍使用 GS 路径，并能读取旧 Joint checkpoint。
2. 坐标模式分别用 8 和 16 维完成前向、反向、保存和读取。检查首步残差为零，更新后 MLP 和 patch projection 能获得梯度，新增分支没有向 Ref 深度传梯度。
3. 固定同一相机、Gaussian 和材质，检查几何结果复用前后的 RGB、深度、法线及增密读取的屏幕空间梯度。
4. 验证单张评估图、双视角训练图、普通材质预览和带 GT 的材质预览都能生成。对同一份材质预测检查 `keep_ref_albedo` 开关仍走现有替换逻辑。

## 6. 生成并使用坐标范围

在项目根目录运行。对 Sofa albedo01 已生成同一份 JSON，后续 Coord 实验可以直接通过 `--coord_bounds` 引用它。

```bash
source scripts/env.sh
SCENE=sofa_outdoor_environment_lighting_76views_sphere_albedo01
REF="output/$SCENE/20261126_210705-ref_ori_r2_20k-6atHif"
BOUNDS="output/$SCENE/coord_bounds.json"

"$REF_MV_PYTHON" scripts/experiments/coord_bounds.py \
  -s "data/$SCENE" --eval -r 2 -m "$REF" --ref_iteration 20000 \
  --percentiles 0.5 99.5 --output "$BOUNDS"
```

在原本的 Joint 命令中加入 `--joint_feature_source coord --coord_bounds "$BOUNDS"`，并按实验需要指定 `--coord_feature_dim` 和 `--coord_feature_lr`。
