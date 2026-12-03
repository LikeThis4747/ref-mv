# 降低 GS 条件特征自由度的讨论

日期：2026-12-02
状态：讨论中

## 原话记录

> 感觉现在挂在高斯上的feature自由度太高了，几十万个高斯上的n维的feature，要过rasterizer再过mlp。  现在的想法是能不能把这个feature的自由度降低一些，比如不初始化成高斯的feature过reasterizer了，直接就是一个mlp，输入是3d位置啥的，类似fipt的hash的mlp（这个我还没仔细看过，描述的不清楚），如果fipt的方式不行，那就再换更简单的就一个mlp能查询3维位置的点啥的（没搞懂什么叫更简单）。

以上是用户对导师讨论的原话转述。

## 当前实现

每个 Gaussian 持有独立的可训练向量 `f_i ∈ R^D`。rasterizer 用可见性和 alpha 混合把这些向量投到图像上，得到 `[V, D, H, W]`。再用一个共享的、无 bias 的 `Conv2d(D, 1024, kernel_size=14, stride=14)` 得到 `[V, (H/14)×(W/14), 1024]`，加到冻结 MVInverse 的 DINO patch tokens 上。原话中的 MLP 在现有桥接代码里具体是卷积式的线性 patch projection。对 176,313 个 Gaussian 和 16 维特征，逐点向量约 282 万个标量，patch projection 约 321 万个权重，两部分合计约 603 万。降低逐点特征自由度与降低桥接总参数量是两个不同目标。

代码入口：`ref_mv/joint.py` 的 `RefMVModel`、`third_party/ref_gaussian/scene/gaussian_model.py` 的 `initialize_gs_feature`、`third_party/mvinverse/mvinverse/models/mvinverse.py` 的 residual 注入。

逐点独立参数允许相邻 Gaussian 学到不相干的条件值。从这些条件值回传的梯度也能通过 rasterizer 的混合权重影响几何和 opacity。这两点都是现有实现允许的行为。近期球缘材质外溢不足以判定高自由度或者这条梯度链是根因。

## FIPT 已核对的做法

FIPT 在已有场景几何的表面位置查询 BRDF。公开 demo 的 `NGPBRDF` 把位置归一化后输入 tiny-cuda-nn 的多分辨率 HashGrid 和共享 MLP，`[B,3] → [B,5]`，输出 RGB albedo、roughness 和 metallic。源码配置为 32 层级、每级 2 维、hash 表容量上限为每级 `2^19` 条目、MLP 为两层宽度 64 的隐藏层。HashGrid 本身含可训练表，参数量取决于实际分配与配置。共享坐标函数并不自动意味着自由度低或参数少。FIPT 另有带固定位置编码的坐标 MLP 实现，论文把这类 MLP 用在发光掩膜。

可借鉴的是用一个由世界坐标查询的共享函数表达场景属性。FIPT 原版输出物理材质，本项目讨论的替代物如果仍输出 MVInverse 的条件特征，就是新的接法。把 FIPT 的材质直接送进着色则会改变研究对象，适合作为另一个基线问题。

- [FIPT 论文 §4.5](https://openaccess.thecvf.com/content/ICCV2023/papers/Wu_Factorized_Inverse_Path_Tracing_for_Efficient_and_Accurate_Material-Lighting_Estimation_ICCV_2023_paper.pdf)
- [FIPT 的 NGPBRDF](https://github.com/lwwu2/fipt/blob/main/model/brdf.py)
- [FIPT 的坐标 MLP](https://github.com/lwwu2/fipt/blob/main/model/mlps.py)

## 新增候选（非基线已有）

| 候选 | 查询点和输出 | 能检验什么 |
| --- | --- | --- |
| 在 Gaussian 中心查询共享 MLP，继续 rasterize | `f_i = MLP(x_i)`，后续与当前一样 | 主要检验逐 Gaussian 独立参数是否有必要。保留原有 alpha 混合与 patch projection，但仍需 rasterize 条件特征。 |
| rasterize 后查询可见表面的共享坐标 MLP | 用已有 `surf_depth` 和相机反投影出表面点，查询 `MLP(x)` 得到每像素条件特征，再沿用 patch projection | 对应讨论中取消逐 Gaussian feature 存储与专门的 feature rasterization。Ref 仍需要 rasterize 几何和着色所需属性。 |
| 把同一个坐标 MLP 的输入改成小型 HashGrid | 查询点与输出保持相同，只替换坐标编码 | 检验纯坐标 MLP 是否表达不了材质边界。表大小和层级应作为容量变量。 |

“更简单”可以具体定义为共享的小 MLP，输入归一化的世界坐标 `(x,y,z)`，没有可训练的 hash 表，也没有逐点 embedding。第一版可以用裸坐标，只有出现明显容量不足时再考虑少量固定 Fourier 频带或受限 HashGrid。逐像素查询保留现有 patch 接口，计算量与分辨率和视角数有关。每个 patch 只查一个坐标会更省，但球缘的 patch 可能同时包含球和地毯，这会引入额外的采样差异。

## 待验证与候选实验顺序

1. 若主要目标是检验容量，优先用一组共享 MLP 生成逐 Gaussian 特征，与当前逐点自由向量对照。若主要目标是取消条件特征的 rasterization，则直接比较表面坐标查询版。二者回答不同问题。
2. 表面查询需要先检查 `surf_depth` 在遮挡边缘是否把前后表面混合，以及同一表面能否在不同视角反投影到接近的世界坐标。若让反传经过查询坐标，材质损失仍能经由位置查询和深度回到几何。单独对查询坐标做 stop-gradient 可以隔离该路径，Ref 原本的 RGB、GT N/D 几何梯度仍可训练。固定查询是否要作为对照，需在实验前确定。
3. 对照使用相同 Ref checkpoint、视角数、材质替换方式和损失配置，记录总可训练参数、球内和邻近地毯的 metallic/roughness、跨视角一致性及球面法线与深度误差。纯坐标 MLP 若减少外溢但抹平边界，再用相同查询方式试小容量 HashGrid。当前没有实验证明任何候选能改善球面。
