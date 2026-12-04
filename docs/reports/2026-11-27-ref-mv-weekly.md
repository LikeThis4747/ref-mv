# Ref-MV 周报图册 · 2026 年 11 月 23–27 日

**3 个新增 Outdoor Sofa 数据版本 · 22 次 WSL 训练 · 18 次保存到目标步数**（11 月 28 日复核）

Outdoor 70 视角验证训练流程 → 76 视角亮球检查材质分解 → 同机位暗球验证 → 冻结环境图／保留 Ref albedo。

数据图为输入 RGB。Joint 材质图显示同一视角的原始 MV 与训练后 MV，各 run 的保存视角可能不同。

## 数据集样张

### Outdoor Sofa 70 视角

`sofa_outdoor_environment_lighting_70views_rebuild` · 环境光重建版 · 70 张

| 主视角 | 补充视角 |
| --- | --- |
| `0125.png` | `0129.png` |
| ![0125.png](../../data/sofa_outdoor_environment_lighting_70views_rebuild/train/0125.png) | ![0129.png](../../data/sofa_outdoor_environment_lighting_70views_rebuild/train/0129.png) |

### Outdoor Sofa 76 视角亮球

`sofa_outdoor_environment_lighting_76views_sphere` · 球的线性 albedo 0.8 · 76 张

| 主视角 | 补充视角 |
| --- | --- |
| `0125.png` | `0129.png` |
| ![0125.png](../../data/sofa_outdoor_environment_lighting_76views_sphere/train/0125.png) | ![0129.png](../../data/sofa_outdoor_environment_lighting_76views_sphere/train/0129.png) |

### Outdoor Sofa 76 视角暗球

`sofa_outdoor_environment_lighting_76views_sphere_albedo01` · 同机位 · 球的线性 albedo 0.1 · 76 张

| 主视角 | 补充视角 |
| --- | --- |
| `0125.png` | `0129.png` |
| ![0125.png](../../data/sofa_outdoor_environment_lighting_76views_sphere_albedo01/train/0125.png) | ![0129.png](../../data/sofa_outdoor_environment_lighting_76views_sphere_albedo01/train/0129.png) |

### GardenSpheres

`gardenspheres` · 公开基线 · COLMAP

**PXL_20210225_140013394.jpg**

![PXL_20210225_140013394.jpg](../../data/gardenspheres/images/PXL_20210225_140013394.jpg)

### 室内 Sofa 原始版

`sofa_0511_refgaussian_sample70` · 历史数据 · 70 张

**0125.png**

![0125.png](../../data/sofa_0511_refgaussian_sample70/train/0125.png)

### 室内 Sofa 坐标修正版

`sofa_0511_refgaussian_sample70_blendercoords` · 上周九组对照 · 70 张

**0125.png**

![0125.png](../../data/sofa_0511_refgaussian_sample70_blendercoords/train/0125.png)

### Office

`office_0422_refgaussian_60views_gtfix` · 历史基线 · 60 张

**0170.png**

![0170.png](../../data/office_0422_refgaussian_60views_gtfix/train/0170.png)

## 本周训练结果

### Outdoor Sofa 70 视角

#### 20261124_230926-ref_r2_20k-kgxJwx

**20k 存档** 

**020000.png**

![020000.png](../../output/sofa_outdoor_environment_lighting_70views_rebuild/20261124_230926-ref_r2_20k-kgxJwx/visualize/020000.png)

#### 20261124_232941-joint_start3k_nv2_r2_30k_gs16

**30k 存档** 30k 材质图的部分边界比原始 MV 更乱。

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/sofa_outdoor_environment_lighting_70views_rebuild/20261124_232941-joint_start3k_nv2_r2_30k_gs16/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_70views_rebuild/20261124_232941-joint_start3k_nv2_r2_30k_gs16/visualize/030000_mvinverse_init.png) |

#### 20261125_015641-joint_start20k_nv2_r2_30k_gs16

**30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/sofa_outdoor_environment_lighting_70views_rebuild/20261125_015641-joint_start20k_nv2_r2_30k_gs16/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_70views_rebuild/20261125_015641-joint_start20k_nv2_r2_30k_gs16/visualize/030000_mvinverse_init.png) |

#### 20261125_142427-ref_r2_20k_normal_smooth045

**20k 存档** 

**020000.png**

![020000.png](../../output/sofa_outdoor_environment_lighting_70views_rebuild/20261125_142427-ref_r2_20k_normal_smooth045/visualize/020000.png)

### Outdoor Sofa 76 视角亮球

#### 20261125_204117-ref_ori_r2_20k

**20k 存档** 0171 球面 SH 项约 0.64，镜面项约 0.08。

**020000.png**

![020000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_204117-ref_ori_r2_20k/visualize/020000.png)

#### 20261125_213729-ref_ori_GT_NDM_r2_20k

**20k 存档** 0171 球面反射强度约 0.96，镜面项约 0.67。

| RGB 与渲染分解 | 材质 GT 对照 |
| --- | --- |
| `020000.png` | `020000_material_gt.png` |
| ![020000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_213729-ref_ori_GT_NDM_r2_20k/visualize/020000.png) | ![020000_material_gt.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_213729-ref_ori_GT_NDM_r2_20k/visualize/020000_material_gt.png) |

#### 20261125_225203-joint_start20k_noGT_nv2_r2_30k_gs16

**预览到 20,002 步，未见 30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `020002.png` | `020002_mvinverse_init.png` |
| ![020002.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_225203-joint_start20k_noGT_nv2_r2_30k_gs16/visualize/020002.png) | ![020002_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_225203-joint_start20k_noGT_nv2_r2_30k_gs16/visualize/020002_mvinverse_init.png) |

#### 20261125_225645-joint_start20k_noGT_nv2_r2_30k_gs16

**30k 存档** 0169 球内金属度约 0.74 → 0.02。

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_225645-joint_start20k_noGT_nv2_r2_30k_gs16/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_225645-joint_start20k_noGT_nv2_r2_30k_gs16/visualize/030000_mvinverse_init.png) |

#### 20261126_135253-joint_start20k_GT_NDM_nv2_r2_30k_gs16

**30k 存档** 0169 球内金属度约 0.76，GT 非金属像素约 42% 被预测成 M>0.5。

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261126_135253-joint_start20k_GT_NDM_nv2_r2_30k_gs16/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261126_135253-joint_start20k_GT_NDM_nv2_r2_30k_gs16/visualize/030000_mvinverse_init.png) |

### Outdoor Sofa 76 视角暗球

#### 20261126_210705-ref_ori_r2_20k-6atHif

**20k 存档** 0171 球面 SH 项约 0.11，镜面项约 0.19。

**020000.png**

![020000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261126_210705-ref_ori_r2_20k-6atHif/visualize/020000.png)

#### 20261126_212422-joint_start20k_noGT_nv2_r2_30k_gs16

**30k 存档** 0169 球内金属度约 0.71 → 0.25。

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261126_212422-joint_start20k_noGT_nv2_r2_30k_gs16/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261126_212422-joint_start20k_noGT_nv2_r2_30k_gs16/visualize/030000_mvinverse_init.png) |

#### 20261126_222928-joint_start3k_noGT_nv2_r2_30k_gs16

**30k 存档** 0176 球内金属度约 1.00，GT 非金属像素约 87% 被预测成 M>0.5（原始 MV 约 1.6%）。

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261126_222928-joint_start3k_noGT_nv2_r2_30k_gs16/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261126_222928-joint_start3k_noGT_nv2_r2_30k_gs16/visualize/030000_mvinverse_init.png) |

#### 20261127_152830-joint_start20k_noGT_nv2_r2_30k_gs16_envFrozen

**30k 存档** cubemap 学习率为 0。材质效果待同视角比较。

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261127_152830-joint_start20k_noGT_nv2_r2_30k_gs16_envFrozen/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261127_152830-joint_start20k_noGT_nv2_r2_30k_gs16_envFrozen/visualize/030000_mvinverse_init.png) |

#### 20261127_164902-joint_start20k_noGT_nv2_r2_30k_gs16_keepRefAlbedo

**预览到 22,000 步，未见 30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `022000.png` | `022000_mvinverse_init.png` |
| ![022000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261127_164902-joint_start20k_noGT_nv2_r2_30k_gs16_keepRefAlbedo/visualize/022000.png) | ![022000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261127_164902-joint_start20k_noGT_nv2_r2_30k_gs16_keepRefAlbedo/visualize/022000_mvinverse_init.png) |

#### 20261127_171244-joint_start20k_noGT_nv2_r2_30k_gs16_keepRefAlbedo

**30k 存档** 渲染保留 Ref albedo，M/R 来自 MV。材质效果待同视角比较。

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261127_171244-joint_start20k_noGT_nv2_r2_30k_gs16_keepRefAlbedo/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261127_171244-joint_start20k_noGT_nv2_r2_30k_gs16_keepRefAlbedo/visualize/030000_mvinverse_init.png) |

### GardenSpheres

#### 20261123_153349-joint_start3k_nv2_r8_30k_gs16

**30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/gardenspheres/20261123_153349-joint_start3k_nv2_r8_30k_gs16/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/gardenspheres/20261123_153349-joint_start3k_nv2_r8_30k_gs16/visualize/030000_mvinverse_init.png) |

#### 20261123_190030-joint_start20k_nv2_r8_30k_gs16

**30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/gardenspheres/20261123_190030-joint_start20k_nv2_r8_30k_gs16/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/gardenspheres/20261123_190030-joint_start20k_nv2_r8_30k_gs16/visualize/030000_mvinverse_init.png) |

#### 20261123_233049-joint_start3k_nv2_r8_30k_gs8

**30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/gardenspheres/20261123_233049-joint_start3k_nv2_r8_30k_gs8/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/gardenspheres/20261123_233049-joint_start3k_nv2_r8_30k_gs8/visualize/030000_mvinverse_init.png) |

#### 20261124_025725-joint_start20k_nv2_r8_30k_gs8

**30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/gardenspheres/20261124_025725-joint_start20k_nv2_r8_30k_gs8/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/gardenspheres/20261124_025725-joint_start20k_nv2_r8_30k_gs8/visualize/030000_mvinverse_init.png) |

#### 20261125_140006-ref_r4_20k_normal_smooth

**预览到 6,000 步，未见 20k 存档** 

**006000.png**

![006000.png](../../output/gardenspheres/20261125_140006-ref_r4_20k_normal_smooth/visualize/006000.png)

#### 20261127_195210-joint_start20k_keep_ref_albedo

**预览到 21,000 步，未见 30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `021000.png` | `021000_mvinverse_init.png` |
| ![021000.png](../../output/gardenspheres/20261127_195210-joint_start20k_keep_ref_albedo/visualize/021000.png) | ![021000_mvinverse_init.png](../../output/gardenspheres/20261127_195210-joint_start20k_keep_ref_albedo/visualize/021000_mvinverse_init.png) |

#### 20261127_200158-joint_start20k_r8_30k_gs16_keep_ref_albedo

**30k 存档** 

| RGB 与渲染分解 | MV 材质 Init / Current |
| --- | --- |
| `030000.png` | `030000_mvinverse_init.png` |
| ![030000.png](../../output/gardenspheres/20261127_200158-joint_start20k_r8_30k_gs16_keep_ref_albedo/visualize/030000.png) | ![030000_mvinverse_init.png](../../output/gardenspheres/20261127_200158-joint_start20k_r8_30k_gs16_keep_ref_albedo/visualize/030000_mvinverse_init.png) |

## 前向诊断

### GS16 残差强度回放

`20261125_225645-joint_start20k_noGT_nv2_r2_30k_gs16`

亮球 20k Joint 的 30k 回放。关闭 → 全量残差，球内 M 0.686 → 0.012，重渲染 15.69 → 30.78 dB。

**gs16-ablation.png**

![gs16-ablation.png](../../ai-workspace/sofa-diagnosis/gs16-ablation.png)

### 亮球 20k 金属度扫描

`20261125_225645-joint_start20k_noGT_nv2_r2_30k_gs16`

球内 RGB MAE：M=0 为 0.045–0.069，M=1 为 0.625–0.655。

**sphere_comparison.png**

![sphere_comparison.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_225645-joint_start20k_noGT_nv2_r2_30k_gs16/diagnostics_material_sweep_20k/sphere_comparison.png)

### 亮球无 GT 与 GT NDM Ref 比较

`20261125_225645-joint_start20k_noGT_nv2_r2_30k_gs16`

换成 GT NDM Ref 后，M=0 的误差优势消失，M=1 时球仍偏暗。

**sphere_comparison.png**

![sphere_comparison.png](../../output/sofa_outdoor_environment_lighting_76views_sphere/20261125_225645-joint_start20k_noGT_nv2_r2_30k_gs16/diagnostics_compare_ref20k_metallic/sphere_comparison.png)

### 暗球 20k 金属度扫描

`20261126_212422-joint_start20k_noGT_nv2_r2_30k_gs16`

球内 RGB MAE：M=0 为 0.044–0.071，M=1 为 0.261–0.273。

**sphere_comparison.png**

![sphere_comparison.png](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261126_212422-joint_start20k_noGT_nv2_r2_30k_gs16/diagnostics_material_sweep_20k/sphere_comparison.png)

## 上周室内 Sofa 对照

无 GT／GT ND／GT NDRM × Ref 20k／3k Joint／20k Joint。ND 的 20k 接入组缺 30k 存档。

[完整实验名、材质指标与逐视角图片](2026-11-20-sofa-material-analysis.md)

| 无 GT 方法对照 · 0217 | 含 GT 监督组 · 0217 |
| --- | --- |
| `main-0217.png` | `all-0217.png` |
| ![main-0217.png](../../ai-workspace/sofa-material-20261120/main-0217.png) | ![all-0217.png](../../ai-workspace/sofa-material-20261120/all-0217.png) |

**loss.png**

![loss.png](../../ai-workspace/sofa-material-20261120/loss.png)

训练统计口径为 WSL 的实际运行目录，符号链接去重，按目标步数的 PLY 确认。服务器目录未计入。
