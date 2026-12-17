# 改用 albedo 计算漫反射后，再接入 MVInverse，能否分离材质和光照？

2026-12-15 实验 · 2026-12-16 修订版 · 五个场景

**先看实验怎么跑。** 12 月 15 日脚本做了两件事。第一步改写 Ref-Gaussian 的漫反射公式，从头训练 20,000 步。第二步加载这次训练的结果，让 MVInverse 接管三张材质图，再联合训练 10,000 步。为了看清第一步改了什么，本报告补入了此前独立训练的原版 Ref 作为 A 组。

|组别与训练关系|漫反射如何计算|谁提供材质|接入 MVInverse？|
|---|---|---|---|
|A　原版 Ref · 历史对照 20k|(1 − 反射强度) × base_color|Ref 自己预测|否|
|B　新版 Ref · 从头训练 20k|(1 − 反射强度) × albedo × 法线方向的环境漫射光|Ref 自己预测|否|
|C　新版 Ref + MVInverse · 从 B 续训到 30k|沿用 B 的公式，另乘覆盖率 α|MVInverse 预测 albedo、metallic、roughness，metallic 用作反射强度|**是**|

**只有 B → C 存在训练接续关系。** A 也有 albedo 输出，它参与镜面计算，但原版漫反射使用另一张 base_color。B 让同一张 albedo 也参与漫反射。C 再将这张图和另外两张材质图一起替换，这就是脚本里的 full AMR。脚本没有跑“原版 Ref 直接接入 MVInverse”这一组。

**主要结果**　B 的球面 albedo 已经带有天空倒影。C 的 albedo 中能看清树枝、天空和车身高光，两个测试场景的 RGB 重建却更好。C 重新预测材质，不能据此断定 B 的 albedo 被直接传给了 C。

## 01　A 原版 Ref 与 B 新版 Ref，均未接入 MVInverse

每行是同一场景的同一视角。第二、三列比较两种 Ref 输出的 albedo，第四列给出 B 实际渲染出的漫反射。A 的 albedo 在多处呈现杂色或过亮区域，因此不能将 A 当成干净的材质真值。

[Sofa 单球 A 原版 Ref](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261126_210705-ref_ori_r2_20k-6atHif/visualize/020000.png) [Sofa 单球 原图](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261215_212442-ref_ori_r2_20k_albedoDiffuse-39syr2/visualize/020000.png)  
[Sofa 双球 A 原版 Ref](../../output/sofa_outdoor_double_sphere_92views/20261209_160038-ref_ori_r2_20k-SQJGqQ/visualize/020000.png) [Sofa 双球 原图](../../output/sofa_outdoor_double_sphere_92views/20261215_202257-ref_ori_r2_20k_albedoDiffuse-0q5YL2/visualize/020000.png)  
[GardenSpheres A 原版 Ref](../../output/gardenspheres/20261122_044354-ref_r8_20k-RN6yKY/visualize/020000.png) [GardenSpheres 原图](../../output/gardenspheres/20261215_185200-ref_ori_r8_20k_albedoDiffuse-xa7rJZ/visualize/020000.png)  
[Car A 原版 Ref](../../output/car_outdoor_refgaussian_80views/20261211_173524-ref_ori_r2_20k-hirsHi/visualize/020000.png) [Car 原图](../../output/car_outdoor_refgaussian_80views/20261215_154139-ref_ori_r2_20k_albedoDiffuse-LtEWy2/visualize/020000.png)  
[Sedan A 原版 Ref](../../output/sedan/20261212_162300-ref_ori_r8_20k-nMsPu0/visualize/020000.png) [Sedan 原图](../../output/sedan/20261215_171346-ref_ori_r8_20k_albedoDiffuse-9aKjg3/visualize/020000.png)  



看第一行单球。A 的球体大面积发白，B 的球体呈蓝灰色，能看到上亮下暗的环境结构。花园球面也能辨认天空与树线。B 的颜色更容易辨认，但反射仍混在材质里。

## 02　C 新版 Ref + MVInverse，联合训练到 30k

**下方每行都来自 C，第二、三列都用了 MVInverse。** 第二列把输入 MVInverse 的 Gaussian 特征置零，只保留多视图图像信息。第三列是启用训练后特征的正式结果。两列用同一组相机，比较的是特征的影响。C 与上节 A、B 的保存视角不同，不能跨节逐像素相减。

[Sofa 单球 原图](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261215_213820-joint_start20000_noGT_nv2_r2_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000/visualize/030000_mvinverse_init.png)  


**Sofa 单球**　第三列的球体和椅背都重现了输入中的亮暗结构。真值中这两块区域各自近乎均匀，单纯调整整体曝光无法消掉这些纹理。

[Sofa 双球 原图](../../output/sofa_outdoor_double_sphere_92views/20261215_203632-joint_start20000_noGT_nv2_r2_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000/visualize/030000_mvinverse_init.png)  


**Sofa 双球**　画面下方可见的金属球在真值里呈均匀棕色。关闭特征时预测偏黑，开启后球面出现明亮天空和深色轮廓。前者也有颜色偏差，不能仅凭平滑度判定准确。

[GardenSpheres 原图](../../output/gardenspheres/20261215_191838-joint_start20000_noGT_nv2_r8_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000/visualize/030000_mvinverse_init.png)  


**GardenSpheres**　前球从平滑棕色变成能辨认树枝和天空的镜面图案。右侧金属容器也出现强烈明暗变化。此场景对照图没有 albedo 真值，以输入中的树影形状作为判断依据。

[Car 原图](../../output/car_outdoor_refgaussian_80views/20261215_160030-joint_car_start20000_noGT_nv2_r2_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000/visualize/030000_mvinverse_init.png)  


**Car**　车顶和引擎盖出现绿色树影及高亮条带，真值车漆接近纯黑。车窗边框本身有材质差异，不作为泄漏证据。

[Sedan 原图](../../output/sedan/20261215_173614-joint_start20000_noGT_nv2_r8_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000/visualize/030000_mvinverse_init.png)  


**Sedan**　车门上沿亮带和车窗环境细节增强。缺少材质真值，车身本色与反射较难分开，证据弱于纯色球。

## 03　C 组球面明暗变化有多大？

取球内圆形区域，对每个像素的 RGB 三通道求平均，再计算区域内标准差。数值越大，球内明暗变化越强。

|场景|输入 RGB|关闭 GS|启用 GS|真值 albedo|
|---|---:|---:|---:|---:|
|Sofa 单球|33.0|2.0|35.8|0.0|
|Sofa 双球|33.7|0.5|34.9|0.0|
|GardenSpheres|59.2|2.2|68.7|无|

两组 Sofa 的预测波动都接近输入照片，远高于纯色真值。结合倒影位置，可以排除仅有整体颜色偏差的解释。统计来自单帧 8 位预览，受显示变换影响，不代表线性空间误差或全场景平均。复算时以每个子图左上角为原点，坐标按宽度 248 等比折算，圆心 x、y 和半径依次为 (143,62,25)、(160,114,21)、(104,56,23)。

## 04　RGB 重建与材质分解

|场景|评估视角|A 原版 Ref 20k|B 新版 Ref 20k|C 新版 Ref + MVInverse 30k|C − B|
|---|---|---:|---:|---:|---:|
|GardenSpheres|测试集|26.404|25.893|27.778|+1.885|
|Sedan|测试集|25.526|25.489|29.874|+4.385|
|Car|训练抽样|29.954|29.150|34.712|+5.562|
|Sofa 双球|训练抽样|31.572|29.197|33.368|+4.171|
|Sofa 单球|训练抽样|35.033|32.616|35.649|+3.033|

**按 RGB PSNR（dB）比较，B 在五组中均低于 A，C 均高于 B。** 例如 Sofa 单球从 35.033 降至 32.616，再升至 35.649。A 来自历史运行，GardenSpheres 的法线平滑权重也从 A 的 0 变为 B 的 0.45，不能将差异全部归因于新公式。

取 TensorBoard 的 loss_viewpoint - psnr 末次记录，差值按表内数值计算。后三组只有 train 记录，训练代码抽取 5 个视角。两个测试集的 RGB 都有改善，但额外训练了 10k 且切换了材质来源，增益不能单独归给替换 albedo。RGB 指标也无法判断亮度究竟由哪个分量解释。

## 05　为什么会出现这种结果？

A 原版 Ref 的 surfel 漫反射为 `(1 − refl_strength) × base_color`。B、C 两阶段开启 `--surfel_diffuse_albedo`，改为 `(1 − refl_strength) × albedo × diffuse_light(normal)`，最后加上镜面项。Ref 的光栅化 albedo 已带覆盖率，MV 输出另乘 alpha。albedo 同时参与镜面计算。

**可能的解释**　当环境光、法线或镜面项没能解释局部亮度时，改变 albedo 也可以降低 RGB 误差。Joint 通过 GS 特征影响三个材质通道，在没有材质真值监督的条件下，可能把输入外观重新写回 albedo。现有结果能显示这种外观偏差，无法区分具体是哪一项先产生误差。

**下一步验证（新增候选，非基线已有）**　优先在 Sofa 单球固定相机和邻帧，保存交接时与 30k 的原始 albedo、漫反射和镜面项，对同一球面掩码比较真值误差。再分别从原版与新版 Ref 20k 接入完全相同的新版 Joint，固定随机种子和训练预算。若仅新版起点明显恶化，才更支持 Ref 初始化的影响。两次 Ref 的几何与光照也可能不同，这个对照仍不能单独归因于 Ref albedo。

## 06　复现实验与证据位置

入口为 `bash scripts/experiments/2026-12-15.sh`。当前执行 Sedan、GardenSpheres、双球、单球，Car 已单独完成，命令保留在脚本注释中。五组均核对了 20k、30k 的 point_cloud 目录及 Joint run_config.txt 指向的 Ref 路径。本次只复核已有输出。

- Ref 从头训练，初始化到 3k，10k 设置间接光起点。Sedan、GardenSpheres 用 r8，其余用 r2。除 Sedan 沿用默认值，其余显式设 normal smooth 0.45。
- Joint 从对应 Ref 20k 接续，MV 权重来自 maddog241/mvinverse，完整替换 albedo、metallic、roughness。coord 8 维，邻居池 8，双视图，环境图与坐标学习率 0.001，patch 学习率 5e-5，残差权重 1 → 0.05，间隔 2k。
- 复核时主仓库 5083aa4，Ref b2419ae，MV 5173880。脚本与 ai-workspace 未跟踪，运行时工作区状态未独立留证。代码依据为 third_party/ref_gaussian/gaussian_renderer/__init__.py 第 406–445 行、third_party/ref_gaussian/train.py 第 678–727 行及 ref_mv/joint.py。
- 下列先列 A 的五个历史目录，再按场景成对列 B、C。所有目录均相对仓库根目录。分别读取 visualize/020000.png 和 visualize/030000_mvinverse_init.png。完整参数见各目录 cfg_args 和 Joint 的 run_config.txt。

- output/car_outdoor_refgaussian_80views/20261211_173524-ref_ori_r2_20k-hirsHi
- output/gardenspheres/20261122_044354-ref_r8_20k-RN6yKY
- output/sedan/20261212_162300-ref_ori_r8_20k-nMsPu0
- output/sofa_outdoor_double_sphere_92views/20261209_160038-ref_ori_r2_20k-SQJGqQ
- output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261126_210705-ref_ori_r2_20k-6atHif
- output/car_outdoor_refgaussian_80views/20261215_154139-ref_ori_r2_20k_albedoDiffuse-LtEWy2
- output/car_outdoor_refgaussian_80views/20261215_160030-joint_car_start20000_noGT_nv2_r2_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000
- output/gardenspheres/20261215_185200-ref_ori_r8_20k_albedoDiffuse-xa7rJZ
- output/gardenspheres/20261215_191838-joint_start20000_noGT_nv2_r8_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000
- output/sedan/20261215_171346-ref_ori_r8_20k_albedoDiffuse-9aKjg3
- output/sedan/20261215_173614-joint_start20000_noGT_nv2_r8_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000
- output/sofa_outdoor_double_sphere_92views/20261215_202257-ref_ori_r2_20k_albedoDiffuse-0q5YL2
- output/sofa_outdoor_double_sphere_92views/20261215_203632-joint_start20000_noGT_nv2_r2_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000
- output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261215_212442-ref_ori_r2_20k_albedoDiffuse-39syr2
- output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261215_213820-joint_start20000_noGT_nv2_r2_30k_coord8_fullAMR_albedoDiffuse_residual1to0.05_step2000