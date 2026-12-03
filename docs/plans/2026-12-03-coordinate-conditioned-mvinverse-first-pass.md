# 基于三维表面坐标的 MVInverse 条件特征方案

日期：2026-12-03
状态：首轮方向与修改范围已确认，具体实现待讨论

## 1. 问题与目标

当前 Joint 为每个 Gaussian 学习一个独立的 `D` 维向量，再通过 rasterizer 得到像素级条件特征。向量参数量随 Gaussian 数量 `N` 增长，为 `N×D`。相邻 Gaussian 可以学到不同的条件值，材质损失也能经特征混合权重回传给几何与 opacity。

近期 Sofa 实验出现过球缘金属度外溢和局部法线退化。现有证据表明这些现象同时出现，逐 Gaussian 特征自由度是否是原因仍需对照实验。

本方案用共享的三维坐标函数生成条件特征，以减少逐点独立参数，并用一致的世界坐标作为跨视角查询依据。研究目标仍是用这些特征给 MVInverse 提供条件，观察材质边界、几何和重渲染如何变化。

## 2. 共同框架与接口

本节是新增候选（非基线已有）。坐标编码和 MLP 架构作为可替换的部分，先确定它们的输入、输出和后续接口。

```text
Ref rasterizer → surf_depth
              → 复用 depths_to_points → 像素对应的世界坐标
              → 场景级坐标归一化 → 共享坐标网络 → 像素级条件特征
              → 现有 patch projection → MVInverse patch token 残差
              → MVInverse 材质输出 → Ref 着色和训练损失
```

| 阶段 | 张量形状 | 含义 |
| --- | --- | --- |
| 每视角的 Ref 深度 | `[1,H,W]` | 与 Joint 裁剪后的 RGB 和相机对齐 |
| 反投影与归一化 | `[H×W,3]` | 世界坐标，所有视角共享同一套场景归一化 |
| 共享坐标网络 | `[H×W,3] → [H×W,D]` | 每个查询位置输出一个条件向量 |
| 调整布局并堆叠视角 | `[V,D,H,W]` | 与当前 rasterized GS feature 的下游接口一致 |
| Patch projection | `[V,D,H,W] → [V,1024,H/14,W/14]` | 用现有的 14×14 卷积把每个 patch 投影为一个 token |
| MVInverse 注入 | `[1,V,P,1024]`，`P=(H/14)×(W/14)` | 按 patch 对齐，与 RGB 对应的 DINO token 逐元素相加 |

- **坐标来源**。沿用 Ref 的 `depths_to_points(camera, surf_depth)`。它用当前视角的相机内外参和未归一化射线，把轴向深度变成世界坐标。同一世界点用同一场景归一化得到相同的坐标输入。跨视角查到的点是否一致，仍取决于可见性和 Ref 深度。
- **特征维度**。`D` 是可配置的条件通道数。方案用现有的 `gs_feature_dim` 表达这一维度，由它同时决定坐标网络输出和 patch projection 的输入通道。8 和 16 都是可选实验值。坐标始终是 3 维，1024 来自当前 MVInverse 的 token 接口。
- **复用范围**。Ref 仍通过 rasterization 计算深度、法线和着色所需属性。变化发生在条件图的来源，条件图从坐标查询得到。首轮保留 patch projection、MVInverse 注入位置及材质替换接口，使结果可与逐 Gaussian 特征方案比较。

本地代码入口为 `third_party/ref_gaussian/utils/point_utils.py::depths_to_points`、`ref_mv/joint.py::RefMVModel` 和 `third_party/mvinverse/mvinverse/models/mvinverse.py::forward`。

## 3. 坐标网络比较

FIPT 的 BRDF 网络和发光掩膜网络分别采用了 Instant-NGP 式 HashGrid 与 NeRF 式位置编码。这里借鉴的是坐标编码和共享网络的方式。FIPT 用查询结果直接表示材质或发光，本方案的查询结果是送给 MVInverse 的条件向量。

| | NeRF 式位置编码 + MLP | Instant-NGP 式 HashGrid + MLP |
| --- | --- | --- |
| 编码 | 对 `xyz` 做固定多频率的 `sin/cos` 变换 | 在多层三维网格中查角点特征，插值后拼接 |
| 可训练参数 | 共享 MLP | 网格特征表和共享 MLP |
| 局部细节 | 由频带和共享 MLP 容量决定，容量不足时可能平滑边界 | 细网格能存储局部差异，表达更灵活，也可能拟合反投影误差 |
| FIPT 参考 | 发光掩膜分支借鉴 NeRF 位置编码 | BRDF 分支借鉴 Instant-NGP，公开代码使用 32 个层级、每级 2 维特征，后接两个宽度 64 的隐藏层 |

NeRF 式编码把空间频率作为固定输入，容量主要由频带和 MLP 控制。HashGrid 让可训练表承担部分局部表达，比较参数量时需要把表和 MLP 一起计算。FIPT 的具体层级、宽度和输出由其材质任务决定，可用来理解设计取舍。

- [FIPT 论文 §4.5](https://openaccess.thecvf.com/content/ICCV2023/papers/Wu_Factorized_Inverse_Path_Tracing_for_Efficient_and_Accurate_Material-Lighting_Estimation_ICCV_2023_paper.pdf) · [FIPT 公开实现](https://github.com/lwwu2/fipt/blob/main/model/brdf.py)
- [NeRF 位置编码 §5.1](https://arxiv.org/abs/2003.08934) · [Instant-NGP 多分辨率哈希编码 §3](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=4)

## 4. 首轮选择与待细化事项

**首轮采用 NeRF 式固定位置编码 + 小型共享 MLP。** 优先检验共享坐标网络能否以可控的容量替代逐 Gaussian 向量，同时保留球的材质边界。若出现明显的局部表达不足，再在同一查询点、相同 `D` 和相同下游接口下对照小容量 HashGrid。

首轮只新增坐标查询生成条件图的分支。Ref-Gaussian 的原有渲染、深度计算、几何更新、损失和阶段切换照旧，原有逐 Gaussian 特征方案保留为对照。新增分支读取当前 Ref 深度的 `detach()` 结果来反投影。它仍能用每一步的最新深度查点，但本分支的梯度在深度输入处截止。原有着色、RGB loss 和 GT N/D 继续使用原张量。

后续逐步确定以下细节：

1. **三维点从哪里来**。复用 Ref 反投影。有限且大于零的深度、同时有渲染覆盖（`alpha > 0`）的像素才查询 MLP，其余位置的新增特征填零。球缘有覆盖的像素先保留。待确定场景归一化范围，并验证同一表面点的跨视角坐标。
2. **编码和 MLP 配置**。参考 FIPT 的位置编码，首轮以 `L=10` 作为起点，即每个坐标计算 10 组正弦和余弦。隐藏层宽度、输出初始化和学习率待细化。记录坐标网络和 patch projection 各自的参数量。
3. **梯度检查**。验证 RGB loss 经 MVInverse 的输入传到坐标 MLP 和 patch projection。单独检查新增分支对 Ref 深度无梯度，同时用原来的损失验证 Ref 参数仍能正常更新。
4. **对照与评价**。固定数据、Joint 起点、视角配置、`D`、材质替换方式与损失，和现有逐 Gaussian 条件分支比较。重点看同视角的球内及邻近地毯材质、球缘误差、跨视角一致性、球面法线与深度。由于首轮同时改变特征参数化与取样方式，如需区分两者贡献，可另加“共享 MLP 在 Gaussian 中心查询，再沿用 feature rasterization”的对照。

## 5. 坐标网络伪代码

两套网络共用接口 `[Q,3] → [Q,D]`。`Q` 是当前批次中有效的表面查询点数，`D = gs_feature_dim`。以下为新增候选（非基线已有），先实现 NeRF 式路径。

### NeRF 式固定位置编码

参考 FIPT 的 `PositionalEncoding`，保留归一化后的原始坐标。对每档频率分别计算三个轴的 sin 和 cos，因此每档增加六列特征。编码没有可训练参数。首轮以 FIPT 的 `L=10` 为参考，含原始坐标共 63 维，最终输出仍是配置指定的 `D`。

```python
# 构造共享网络。L 是频带数，hidden 是隐藏层宽度。
D = config.gs_feature_dim
L = config.num_frequency_bands
hidden = config.mlp_width
encode_dim = 3 + 6 * L
point_mlp = MLP([encode_dim, hidden, hidden, D], hidden_activation=ReLU)

def query_nerf(xyz):                    # [Q,3]，归一化后的世界坐标
    encoded = [xyz]
    for level in range(L):
        angle = (2 ** level) * pi * xyz  # [Q,3]
        encoded += [sin(angle), cos(angle)]
    encoded = concat(encoded, dim=-1)   # [Q,3+6L]
    return point_mlp(encoded)           # [Q,D]，线性输出
```

`L` 控制输入编码的空间频率，`D` 控制输出条件图的通道数。二者独立。两层小 MLP 是草案起点，隐藏层宽度、初始化和学习率留到实现细化。 [FIPT 的位置编码实现](https://github.com/lwwu2/fipt/blob/main/model/mlps.py)

### Instant-NGP 式可训练 HashGrid

每个层级在各自分辨率的三维网格里查询坐标周围的八个角点。哈希把整数角点索引映射到特征表行号，三线性插值把八个角点特征合成一个点特征。多个层级的输出拼接后送进共享 MLP。HashGrid 表与 MLP 都可训练。

```python
# K 是网格层级数，F 是每级特征维数。
point_mlp = MLP([K * F, hidden, hidden, D], hidden_activation=ReLU)

def query_hashgrid(xyz):                # [Q,3]，转换到所选编码器要求的坐标域
    encoded = []
    for level in range(K):
        corners, weights = grid_corners_and_weights(xyz, level)
        indices = table_indices(corners, level)   # [Q,8]，细层经哈希寻址
        corner_features = tables[level][indices]  # [Q,8,F]
        encoded.append(sum(weights[..., None] * corner_features, dim=1))
    return point_mlp(concat(encoded, dim=-1))      # [Q,K*F] → [Q,D]
```

FIPT 公布的 BRDF 分支用 `K=32`、`F=2` 得到 64 维编码，再输出 5 维材质参数。这里的 HashGrid 候选输出 `D` 维条件特征。层级、表容量和坐标域由后续对照配置决定。 [FIPT BRDF 实现](https://github.com/lwwu2/fipt/blob/main/model/brdf.py) · [Instant-NGP 网格插值与哈希寻址](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=4)

## 6. 首轮 NeRF 式 Joint 前向伪代码

```python
D = config.gs_feature_dim
patch_embed = Conv2d(D, 1024, kernel_size=14, stride=14, bias=False)

for camera in cameras:                          # V 个视角
    raster = rasterize_surfel(camera, gaussians, ...)
    depth, alpha = ref_surface_depth_and_alpha(raster)
    query_depth = depth.detach()                # 仅用于新增分支，不改原 depth
    world = depths_to_points(camera, query_depth) # [H*W,3]，现有 Ref 函数
    valid = (isfinite(query_depth) & (query_depth > 0) & (alpha > 0)).flatten()
    xyz = normalize_world(world[valid], bounds)  # [Q,3]，所有视角共享 bounds
    values = query_nerf(xyz)                    # [Q,D]
    pixels = scatter_into_zero_map(values, valid, H * W)  # [H*W,D]
    features.append(pixels.reshape(H, W, D).permute(2, 0, 1))

feature_maps = stack(features)                  # [V,D,H,W]
tokens = patch_embed(feature_maps)              # [V,1024,H/14,W/14]
residual = tokens.flatten(2).transpose(1, 2)[None]  # [1,V,P,1024]
material = mvinverse(images, hidden_patch_residual=residual)
render = shade_surfel(..., material_maps=material)    # 仍使用原 raster 和 Ref 深度
loss = existing_ref_and_joint_losses(render, ...)
```

`ref_surface_depth_and_alpha` 表示复用当前 Ref 的深度和 alpha 计算。其余在伪代码中抽象出的操作用于说明张量流，具体函数边界留到实现阶段。特征填零只用于新增条件图，RGB 和原有损失照常处理。场景包围盒来源仍待细化。首轮验收需要检查相机对齐、至少两种 `D` 的张量形状、残差能到达 MVInverse，以及 RGB loss 能回传到共享 MLP 和 patch projection。
