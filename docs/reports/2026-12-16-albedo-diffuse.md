# Albedo 替换实验｜光照与反射留在了哪里？

2026-12-15 实验 · 12-16 复核 · Ref 20k → Full AMR Joint 30k

**Ref 阶段已能看到环境倒影，Joint 阶段的 albedo 仍明显包含反射。** 最有说服力的是 Sofa 单球。真值是一块均匀的深色，Ref 20k 的球面却能辨出上方天空和下方暗带。到了 Joint 30k，在同一张输入上关闭 GS 特征，球面接近纯色，启用后又出现蓝色天空和亮斑。

这支持“分解问题在 Ref 就已出现”的判断。**尚不能认定 Ref albedo 直接把倒影传给了 MVInverse。** Joint 换掉了 Ref albedo，MVInverse 权重也被冻结。当前能定位到的是，训练后的 GS 特征改变了材质预测。继承的几何、环境光对这个结果各有多大影响，还没有独立对照。

## 01　同一视角，关闭与开启 GS 特征

每行取自同一张 30k 对照图。第二列是将特征置零后重新推理的结果，第三列使用训练后的特征。第二列可用于隔离特征的影响，不能当作 20k 时保存的预测。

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

## 02　球面明暗变化有多大？

取球内圆形区域，对每个像素的 RGB 三通道求平均，再计算区域内标准差。数值越大，球内明暗变化越强。

|场景|输入 RGB|关闭 GS|启用 GS|真值 albedo|
|---|---:|---:|---:|---:|
|Sofa 单球|33.0|2.0|35.8|0.0|
|Sofa 双球|33.7|0.5|34.9|0.0|
|GardenSpheres|59.2|2.2|68.7|无|

两组 Sofa 的预测波动都接近输入照片，远高于纯色真值。结合倒影位置，可以排除仅有整体颜色偏差的解释。统计来自单帧 8 位预览，受显示变换影响，不代表线性空间误差或全场景平均。复算时以每个子图左上角为原点，坐标按宽度 248 等比折算，圆心 x、y 和半径依次为 (143,62,25)、(160,114,21)、(104,56,23)。

## 03　回看 Ref 20k

下图从 Ref 的 020000.png 提取。各阶段随机视角不同，只判断 Ref 是否已经出现相似现象。重点看第三列与第一列相同位置的反射轮廓。

[Sofa 单球 原图](../../output/sofa_outdoor_environment_lighting_76views_sphere_albedo01/20261215_212442-ref_ori_r2_20k_albedoDiffuse-39syr2/visualize/020000.png)  
[Sofa 双球 原图](../../output/sofa_outdoor_double_sphere_92views/20261215_202257-ref_ori_r2_20k_albedoDiffuse-0q5YL2/visualize/020000.png)  
[GardenSpheres 原图](../../output/gardenspheres/20261215_185200-ref_ori_r8_20k_albedoDiffuse-xa7rJZ/visualize/020000.png)  
[Car 原图](../../output/car_outdoor_refgaussian_80views/20261215_154139-ref_ori_r2_20k_albedoDiffuse-LtEWy2/visualize/020000.png)  
[Sedan 原图](../../output/sedan/20261215_171346-ref_ori_r8_20k_albedoDiffuse-9aKjg3/visualize/020000.png)  


单球的蓝灰渐变和亮斑、花园球上的天空与树线、Car 车顶的亮区，在 Ref albedo 中已可辨认。双球场景较大球上也保留局部暗斑，但倒影弱于输入。反射形状比普通明暗梯度更有辨识度，后者还可能受覆盖率、几何或真实底色影响。

## 04　RGB 重建与材质分解

|场景|评估视角|Ref 20k PSNR|Joint 30k PSNR|变化 dB|
|---|---|---:|---:|---:|
|GardenSpheres|测试集|25.893|27.778|+1.885|
|Sedan|测试集|25.489|29.874|+4.385|
|Car|训练抽样|29.150|34.712|+5.562|
|Sofa 双球|训练抽样|29.197|33.368|+4.171|
|Sofa 单球|训练抽样|32.616|35.649|+3.033|

取 TensorBoard 的 loss_viewpoint - psnr 末次记录，差值按表内数值计算。后三组只有 train 记录，训练代码抽取 5 个视角。两个测试集的 RGB 都有改善，但额外训练了 10k 且切换了材质来源，增益不能单独归给替换 albedo。RGB 指标也无法判断亮度究竟由哪个分量解释。

## 05　为什么会出现这种结果？

原 surfel 漫反射为 `(1 − refl_strength) × base_color`。本次两阶段开启 `--surfel_diffuse_albedo`，改为 `(1 − refl_strength) × albedo × diffuse_light(normal)`，最后加上镜面项。Ref 的光栅化 albedo 已带覆盖率，MV 输出另乘 alpha。albedo 同时参与镜面计算。

**可能的解释**　当环境光、法线或镜面项没能解释局部亮度时，改变 albedo 也可以降低 RGB 误差。Joint 通过 GS 特征影响三个材质通道，在没有材质真值监督的条件下，可能把输入外观重新写回 albedo。现有结果能显示这种外观偏差，无法区分具体是哪一项先产生误差。

**下一步验证（新增候选，非基线已有）**　优先在 Sofa 单球固定相机和邻帧，保存交接时与 30k 的原始 albedo、漫反射和镜面项，对同一球面掩码比较真值误差。再分别从原版与新版 Ref 20k 接入完全相同的新版 Joint，固定随机种子和训练预算。若仅新版起点明显恶化，才更支持 Ref 初始化的影响。两次 Ref 的几何与光照也可能不同，这个对照仍不能单独归因于 Ref albedo。

## 06　复现实验与证据位置

入口为 `bash scripts/experiments/2026-12-15.sh`。当前执行 Sedan、GardenSpheres、双球、单球，Car 已单独完成，命令保留在脚本注释中。五组均核对了 20k、30k 的 point_cloud 目录及 Joint run_config.txt 指向的 Ref 路径。本次只复核已有输出。

- Ref 从头训练，初始化到 3k，10k 设置间接光起点。Sedan、GardenSpheres 用 r8，其余用 r2。除 Sedan 沿用默认值，其余显式设 normal smooth 0.45。
- Joint 从对应 Ref 20k 接续，MV 权重来自 maddog241/mvinverse，完整替换 albedo、metallic、roughness。coord 8 维，邻居池 8，双视图，环境图与坐标学习率 0.001，patch 学习率 5e-5，残差权重 1 → 0.05，间隔 2k。
- 复核时主仓库 5083aa4，Ref b2419ae，MV 5173880。脚本与 ai-workspace 未跟踪，运行时工作区状态未独立留证。代码依据为 third_party/ref_gaussian/gaussian_renderer/__init__.py 第 406–445 行、third_party/ref_gaussian/train.py 第 678–727 行及 ref_mv/joint.py。
- 以下目录均相对仓库根目录。分别读取 visualize/020000.png 和 visualize/030000_mvinverse_init.png。完整参数见各目录 cfg_args 和 Joint 的 run_config.txt。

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