# 基于三维表面坐标的 MVInverse 条件特征方案

日期：2026-12-03
状态：方案草案，首轮编码方向已确认，实施细节待细化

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

后续逐步确定以下细节：

1. **查询范围与坐标约定**。确定场景归一化的边界来源，以及无效深度、低 alpha 和球缘混合深度如何处理。用同一表面的跨视角投影检查坐标对齐。
2. **编码和 MLP 配置**。确定频带、隐藏层宽度、输出初始化和学习率。记录坐标网络与 patch projection 各自的参数量。
3. **梯度边界**。确定是否让材质损失经查询坐标回到 Ref 深度。若同时改变梯度路径，需要在对照中说明这一变化。
4. **对照与评价**。固定数据、Joint 起点、视角配置、`D`、材质替换方式与损失，和现有逐 Gaussian 条件分支比较。重点看同视角的球内及邻近地毯材质、球缘误差、跨视角一致性、球面法线与深度。由于首轮同时改变特征参数化与取样方式，如需区分两者贡献，可另加“共享 MLP 在 Gaussian 中心查询，再沿用 feature rasterization”的对照。
