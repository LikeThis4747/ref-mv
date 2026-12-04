# Sofa 实验分析

场景 `sofa_0511_refgaussian_sample70_blendercoords` · 2026-11-20

## 1. 无 GT 主结果

所有方法在相同的 **70 个训练视角**重渲染。GT 材质仅用于评估。Ref 在 20k 结束，两组 Joint 在 30k 结束。

| 方法 | RGB PSNR ↑ | RGB SSIM ↑ | RGB MAE ↓ | Albedo MAE ↓ | Metallic MAE ↓ | Roughness MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Ref-Gaussian 20k | **36.62** | 0.97261 | 0.00924 | 0.36673 | **0.05565** | 0.35535 |
| MVInverse + Ref 渲染器 | 27.62 | 0.93480 | 0.02813 | 0.20419 | 0.12138 | **0.23769** |
| Joint 3k → 30k | 35.05 | 0.96890 | 0.01065 | **0.10138** | 0.23552 | 0.33436 |
| Joint 20k → 30k | 36.33 | **0.97457** | **0.00874** | 0.19988 | 0.12365 | 0.24310 |

Metallic 分开看整图和金属区域。Ref 列用其反射强度图作代理。金属区域定义为 GT metallic > 0.5。

| Metallic MAE ↓ | Ref 20k | MVInverse | Joint 3k | Joint 20k |
|---|---:|---:|---:|---:|
| GT 有效像素 | **0.05565** | 0.12138 | 0.23552 | 0.12365 |
| GT 金属像素 | 0.74575 | 0.41706 | **0.34975** | 0.43914 |

[全部指标汇总](../../ai-workspace/sofa-material-20261120/metrics-70-summary.csv) · [70 视角逐帧数据](../../ai-workspace/sofa-material-20261120/metrics-0.csv)

### MVInverse 论文采用的材质指标

| 配置 | 方法 | Albedo PSNR ↑ | Albedo SSIM ↑ | Roughness RMSE ↓ | Metallic RMSE ↓ |
|---|---|---:|---:|---:|---:|
| 无 GT | Ref-Gaussian 20k | 7.45 | 0.25234 | 0.41980 | **0.11117** |
| 无 GT | 原始 MVInverse | 13.08 | **0.71527** | **0.26108** | 0.18129 |
| 无 GT | Joint 3k → 30k | **17.67** | 0.71337 | 0.37674 | 0.31548 |
| 无 GT | Joint 20k → 30k | 13.29 | 0.71111 | 0.26730 | 0.17215 |
| GT ND | Ref 20k | 7.20 | 0.23006 | 0.42397 | 0.12340 |
| GT ND | Joint 3k → 30k | 13.91 | 0.70328 | 0.29977 | 0.22976 |
| GT NDRM | Ref 20k | 6.75 | 0.22652 | 0.03219 | 0.04099 |
| GT NDRM | Joint 3k → 30k | 12.95 | 0.70019 | 0.26731 | 0.16845 |
| GT NDRM | Joint 20k → 30k | 12.81 | 0.69992 | 0.27964 | 0.20418 |

粗体标出无 GT 主对照的最优值。沿用 Sofa 的 70 个训练视角和 GT mask。Albedo 在 [0, 1] 线性值域评估，无亮度对齐。SSIM 仅使用完全位于 mask 内的 11×11 窗口。RMSE 先对每个视角的有效像素计算，再对视角取均值。Ref 的 metallic 列使用反射强度图作代理。GT ND 的 20k 切入组沿用原表的 checkpoint 缺失处理。

[逐视角材质指标](../../ai-workspace/sofa-material-20261120/metrics-mvinverse-0.csv) · [MVInverse 论文 §4.2](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_MVInverse_Feed-forward_Multiview_Inverse_Rendering_in_Seconds_CVPR_2026_paper.pdf)

## 2. 同视角 RGB 与材质

各图按相同顺序列出 GT、Ref、MVInverse、3k Joint、20k Joint。每行从左到右是最终 RGB、albedo、metallic／Ref 反射强度、roughness。

**视角 0159 · 沙发和地板**。对照地板木纹、沙发颜色和墙面斑块。

![视角 0159 的无 GT 对照](../../ai-workspace/sofa-material-20261120/高清对照/main-0159.png)

| 方法 | RGB | Albedo | Metallic | Roughness |
|---|---|---|---|---|
| GT | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0159/GT/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0159/GT/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0159/GT/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0159/GT/Roughness.png) |
| Ref | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Ref/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Ref/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Ref/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Ref/Roughness.png) |
| MVInverse | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0159/MVInverse%20%2B%20Ref%20renderer/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0159/MVInverse%20%2B%20Ref%20renderer/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0159/MVInverse%20%2B%20Ref%20renderer/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0159/MVInverse%20%2B%20Ref%20renderer/Roughness.png) |
| 3k Joint | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Joint%203k/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Joint%203k/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Joint%203k/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Joint%203k/Roughness.png) |
| 20k Joint | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Joint%2020k/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Joint%2020k/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Joint%2020k/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0159/No%20GT%20Joint%2020k/Roughness.png) |

**视角 0213 · 俯视椅子和地毯**。对照椅面是否被判为金属，以及地毯和地板的粗糙度分界。

![视角 0213 的无 GT 对照](../../ai-workspace/sofa-material-20261120/高清对照/main-0213.png)

| 方法 | RGB | Albedo | Metallic | Roughness |
|---|---|---|---|---|
| GT | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0213/GT/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0213/GT/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0213/GT/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0213/GT/Roughness.png) |
| Ref | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Ref/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Ref/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Ref/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Ref/Roughness.png) |
| MVInverse | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0213/MVInverse%20%2B%20Ref%20renderer/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0213/MVInverse%20%2B%20Ref%20renderer/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0213/MVInverse%20%2B%20Ref%20renderer/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0213/MVInverse%20%2B%20Ref%20renderer/Roughness.png) |
| 3k Joint | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Joint%203k/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Joint%203k/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Joint%203k/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Joint%203k/Roughness.png) |
| 20k Joint | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Joint%2020k/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Joint%2020k/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Joint%2020k/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0213/No%20GT%20Joint%2020k/Roughness.png) |

**视角 0217 · 茶几、椅子和边桌**。对照细金属边缘、茶几纹理和最终 RGB。

![视角 0217 的无 GT 对照](../../ai-workspace/sofa-material-20261120/高清对照/main-0217.png)

| 方法 | RGB | Albedo | Metallic | Roughness |
|---|---|---|---|---|
| GT | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0217/GT/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0217/GT/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0217/GT/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0217/GT/Roughness.png) |
| Ref | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Ref/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Ref/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Ref/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Ref/Roughness.png) |
| MVInverse | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0217/MVInverse%20%2B%20Ref%20renderer/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0217/MVInverse%20%2B%20Ref%20renderer/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0217/MVInverse%20%2B%20Ref%20renderer/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0217/MVInverse%20%2B%20Ref%20renderer/Roughness.png) |
| 3k Joint | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Joint%203k/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Joint%203k/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Joint%203k/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Joint%203k/Roughness.png) |
| 20k Joint | [RGB](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Joint%2020k/RGB.png) | [Albedo](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Joint%2020k/Albedo.png) | [Metallic](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Joint%2020k/Metallic.png) | [Roughness](../../ai-workspace/sofa-material-20261120/高清对照/0217/No%20GT%20Joint%2020k/Roughness.png) |

[视角 0141 · 房间斜角](../../ai-workspace/sofa-material-20261120/main-0141.png)

**原始 Ref 的 SH base color 基线**。从无 GT Ref 20k checkpoint 重渲染同三个视角，单独展示用于 diffuse 的 SH `base_color`、乘以 `(1 - refl_strength)` 后的 `diffuse_map`，以及用于镜面反射的 `ori_color` albedo。原版训练面板的返回键 `base_color_map` 对应最后一列。报告材质表中的 Ref Albedo 也对应最后一列，SH base color 仅在下图作视觉对照。

![原始 Ref-Gaussian 的 SH base color、diffuse 和 albedo](../../ai-workspace/sofa-material-20261120/ref-base-color-hd.png)

## 3. 训练 Loss

![无 GT 的 6k 重置与 20k 后 loss 放大图](../../ai-workspace/sofa-material-20261120/loss-no-gt-detail.png)

![九组训练 loss 曲线](../../ai-workspace/sofa-material-20261120/loss.png)

全程图用 250 步滑动平均，局部图左侧用 20 步平均。日志 tag `total_loss` 实际存的是 RGB 重建项（L1 + DSSIM）。`normal_loss` 是渲染法线与深度导出法线的一致性项。各项 GT 监督 loss 没有单独写入历史日志。Joint 的 `gs_feature` 通过渲染目标反传更新，代码没有为它定义独立 loss。

## 4. GT 监督辅助对照

ND 使用 GT normal、depth。NDRM 额外使用 GT roughness、metallic。下表使用同一批 70 视角。ND 的 20k 切入组缺少可用的 30k checkpoint，旧材质图只到 24k，未混入最终指标。

| 方法 | RGB PSNR ↑ | RGB SSIM ↑ | Albedo MAE ↓ | Metallic MAE ↓ | Roughness MAE ↓ |
|---|---:|---:|---:|---:|---:|
| ND Ref 20k | 36.81 | 0.97255 | 0.37530 | 0.06683 | 0.35973 |
| ND Joint 3k → 30k | 37.01 | 0.97715 | 0.18402 | 0.16773 | 0.27517 |
| NDRM Ref 20k | 36.81 | 0.97335 | 0.38427 | 0.02279 | 0.01716 |
| NDRM Joint 3k → 30k | 37.21 | 0.97745 | 0.20857 | 0.12161 | 0.24331 |
| NDRM Joint 20k → 30k | 34.12 | 0.97001 | 0.21148 | 0.14861 | 0.25605 |

[视角 0159 全部组别](../../ai-workspace/sofa-material-20261120/all-0159.png) · [视角 0217 全部组别](../../ai-workspace/sofa-material-20261120/all-0217.png) · [NDRM 的 GT 通道逐项对照](../../ai-workspace/sofa-material-20261120/gt-ndrm.png)

## 5. 分析

- **RGB 收益取决于基线。** 20k Joint 相比直接使用 MVInverse 材质渲染提高 **8.70 dB**，70/70 个视角 PSNR 更高。相比纯 Ref，它的 SSIM 和 RGB MAE 略优，平均 PSNR 低 **0.30 dB**，只在 25/70 个视角胜出。当前结果支持它修复直接替换材质造成的 RGB 损失。
- **材质收益主要来自修正 Ref 的 albedo 和 roughness。** 20k Joint 的两项误差分别比 Ref 低约 **45%** 和 **32%**，视觉上也消除了大块彩色伪影。相对 MVInverse，albedo MAE 只下降约 **2.1%**，roughness 和 metallic MAE 都略升。3k Joint 的 albedo MAE 更低，但墙面有斑块，地板纹理更模糊，且较多非金属区域被判成金属。
- **GT 对照揭示了材质和 RGB 可以分开变化。** NDRM 的纯 Ref 已能复原清晰的 roughness 分区（MAE **0.0172**）。3k Joint 的 RGB PSNR 升到 **37.21 dB**，roughness MAE 却升到 **0.2433**。渲染器的漫反射项仍使用 rasterized `base_color`，MVInverse 的替换 albedo 传入镜面计算，因此 RGB 拟合好不能单独验证三张材质图的准确性。
- **周期性小峰符合参数重置行为。** Densification 阶段每 3k 步重置 opacity 和 reflection。无 GT Ref 在 6k 重置前 50 步、重置后前 50 步、重置后第 151–200 步的平均 RGB loss 分别为 **0.0255、0.1813、0.0266**。20k 后 densification 停止，3k 周期峰随之消失。20k 附近还重合了间接光阶段切换。
- **论文主张的边界。** 当前无 GT 结果支持 20k Joint 改善 Ref 的 albedo 和 roughness，并改善直接使用 MVInverse 材质时的 RGB。数据集没有留出视角，纯 Ref 和 Joint 的训练预算不同。检验是否同时超过两条基线，需要留出视角、同预算 Ref 和同一 Joint checkpoint 下关闭 GS feature residual 的对照。

## 评估记录

- RGB 在 `[0, 1]` 整图上逐视角算 PSNR、SSIM 和 MAE 后取均值。材质 MAE 只用 GT 有效像素，albedo 在线性数值域直接比较，无亮度对齐。按 `-r 2` 缩放再统一裁到 14 的倍数。
- MVInverse 和 Joint 都用目标视角与一个按相机邻域排序的邻居。MVInverse 的材质来自原始模型，RGB 用 20k 无 GT Ref 的几何、光照和渲染器合成。
- 无 GT 主实验对应 `20261118_211059`、`20261118_212604`、`20261118_234640`。20k Joint 从对应的 Ref 20k checkpoint 启动。实验输出位于 WSL 的 `~/ref-mv/output/sofa_0511_refgaussian_sample70_blendercoords/`，Joint 的训练命令可见各目录的 `run_config.txt`。
- 重渲染使用 WSL `~/ref-mv` 的 `8d8181a` 工作树，当时有本地修改。各 run 的训练时源码快照未逐一核验。[评估脚本](../../ai-workspace/sofa-material-20261120/evaluate.py) · [全程 loss 脚本](../../ai-workspace/sofa-material-20261120/loss.py) · [局部 loss 脚本](../../ai-workspace/sofa-material-20261120/loss-detail.py)

