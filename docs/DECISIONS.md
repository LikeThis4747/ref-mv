# 已确认决定

这里只记录已经确认的项目决定。讨论中的候选方案放在 `docs/discussions/`。

## D-001：独立工作区

- 日期：2026-10-14
- 状态：已确认
- Ref+MV 使用独立的 `ref-mv/` 目录；旧 `claude/` 只作为 FIPT/MVInverse 背景资料，不自动继承其 V6 主线。

## D-002：上游基线只读

- 日期：2026-10-14
- 状态：已确认
- `/home/disk9/wsq/ENVS/mvinverse` 和 `/home/disk9/wsq/ENVS/ref-gaussian` 作为原始基线保留且不修改；开发使用其位于 `ref-mv/third_party/` 的副本，联合逻辑放在 `ref-mv/ref_mv/`。

## D-003：轻量文档结构

- 日期：2026-10-14
- 状态：已确认
- 项目文档统一放在 `docs/` 的对应位置，不在根目录复制多套说明；根目录只保留必要入口文件以及已确认的 `ref_mv/`、`third_party/` 和 `configs/` 代码结构。本轮不新增自动化测试或实验脚本。

## D-004：先讨论确认，再实现

- 日期：2026-10-14
- 状态：已确认
- 在 feature 投影、token 注入、冻结边界、renderer 和 RGB loss 尚未明确前，不把候选闭环写成正式架构，也不启动训练或实验。

## D-005：记忆按短期/长期分层

- 日期：2026-10-14
- 状态：已确认
- 记忆放在 `docs/memory/`，短期和长期分开，每条带日期；过期内容进入 `docs/memory/archive/`。不把记忆系统作为第二套项目真相。

## D-006：基线优先与新增方法显式标注

- 日期：2026-10-15
- 状态：已确认
- 任何接口、特征变换、融合、loss、初始化和训练设计，都必须先核对 MVInverse 或 Ref-Gaussian 的已有实现。
- 基线已有做法时默认优先复用；偏离基线的内容必须明确标注为“新增候选（非基线已有）”，说明依据和额外风险，并在用户确认前保持候选状态。
- 不允许把助手自行提出的结构无标注地混入基线事实或写成默认方案。

## D-007：首轮采用 DINO 后直接残差注入

- 日期：2026-10-16
- 状态：已确认
- 首轮采用方案 A：RGB 走完冻结 DINO 后，在最终 `hidden_patches` 与 MVInverse `decode()` 之间注入 GS tokens。
- 屏幕空间 Gaussian feature 使用 `Conv2d(C, 1024, kernel_size=14, stride=14, bias=False)` 转成 patch tokens；首轮 `C=1`。
- Gaussian feature 零初始化，GS patch convolution 使用非零默认权重初始化，GS tokens 与 `hidden_patches` 直接相加。
- 首轮不增加 gate、额外 LayerNorm、MLP、乘法、拼接或 cross-attention。

## D-008：首轮使用原始 alpha-premultiplied Gaussian feature

- 日期：2026-10-16
- 状态：已确认
- 新增 Gaussian feature 直接使用 Ref rasterizer 返回的 `rendered_feature = sum_i(T_i * alpha_i * f_i)`。
- 首轮不除以累计 `render_alpha`，也不额外拼接 alpha 通道或增加低-alpha阈值/mask。
- 这沿用 Ref-Gaussian 当前通用 feature 的输出方式；若后续确认边缘或低覆盖区域存在问题，再单独比较 alpha normalization。

## D-009：首轮采用随机小规模多视角、全部视角 RGB 监督

- 日期：2026-10-16
- 状态：部分撤回（2026-10-19）
- 仍保留：每轮使用 `N` 个训练相机，分别 splat feature，一次送入 MVInverse，并对全部 `N` 个输出视角执行 Ref surfel rendering；各视角 RGB loss 求平均后统一反传。
- 本阶段只实现多视角训练能力，不预先启动 `N=1`、`N=2` 或正式训练；实际运行顺序和正式 `N` 由用户后续安排。
- 已撤回：相机不再默认完全随机选取。最终由 D-015 确认为先随机选 anchor，再从按相机中心距离预计算的 top-K 邻域中选择其余视角。

## D-010：复用 Ref 的 `-r` 缩放并最小裁切到 14 的倍数

- 日期：2026-10-16
- 修订：2026-10-23，明确未被当前路径使用的 `refl_mask` 不纳入首轮改动
- 状态：已确认
- 不预处理或复制数据集，不重跑 COLMAP，也不建立第二套 joint camera；继续使用 Ref-Gaussian 原有 `-r` 分辨率缩放和内参缩放流程。
- 在 `-r` 完成 resize 后，只从图像右侧和下侧裁掉不足 14 倍数的部分：`W14=(W//14)*14`、`H14=(H//14)*14`，每个方向最多损失 13 像素。
- 因裁切不移动左上角坐标原点，已缩放的 `K` 以及 `R/T` 保持不变；联合路径实际使用的 RGB/alpha 执行相同裁切。当前未被训练或 loss 读取的 `refl_mask` 保留上游行为，不做无关修改。
- 必须使用裁后 `H14/W14` 与原 `K` 更新 `HWK`，由 `fx/fy` 和裁后尺寸重算 `FoVx/FoVy`，并重建 `projection_matrix/full_proj_transform`。不能只裁图像而保留旧投影参数。

## D-011：按 Ref 原计算边界拆出 rasterization 与 shading

- 日期：2026-10-16
- 状态：初版已撤回（2026-10-20）
- 原方案能让每个视角只 rasterize 一次，但需要较大范围移动 `render_surfel()` 代码。初版优先降低基线改动与回归风险，暂不拆函数。
- 初版只给原 `render_surfel()` 增加可选的 `gaussian_feature`、`material_maps` 和 `return_gs_feature`：第一次返回可微 `gs_feature`，第二次仍走原函数并在 shading 前覆盖 A/M/R。
- 代价是每个联合视角 rasterize 两次；先实测 `N=1/2/4` 的时间与显存，确有瓶颈后再考虑拆分优化。
- 原变量名 `base_color/albedo/refl_strength/roughness/specular/final_image` 继续保持不变。

## D-012：首轮直接用 MV A/M/R 替换 surfel 的同义二维入口

- 日期：2026-10-16
- 状态：已确认
- 联合 shading 使用 `MV albedo -> albedo`、`MV metallic -> refl_strength`、`MV roughness -> roughness`。该接口关系与原 surfel 公式继续保留；“其余 Ref 中间量冻结”不再视为已确认决定，联合阶段哪些 Ref 参数继续训练另行讨论。
- 继续使用原 surfel 公式 `final_image = (1-refl_strength) * base_color + specular`，不在首轮把 diffuse 改为 volume 形式。
- 因此 MV albedo 在首轮主要通过 specular `F0` 起作用；这是保留 Ref surfel 基线公式的已知限制，不把它误写为标准 diffuse albedo 已被完整接入。

## D-013：上游代码复用与改动标注

- 日期：2026-10-16
- 状态：已确认
- 原始上游目录继续只读。能直接 import/call 的 Ref/MV 类、函数和算子必须直接复用；没有所需插入点时，只在 `third_party/` 开发副本中做最小接口修改，联合编排放在 `ref_mv/`。
- 提取内容必须注明上游仓库、文件和基准 commit，并用注释区分“上游原代码”和“REF-MV 新增/修改”；不得自行重写 PBR 公式、相机数学或 MV heads。

## D-014：采用“项目包 + third_party 上游副本”目录结构

- 日期：2026-10-17
- 修订：2026-10-23，撤销本轮新增实验脚本和自动化测试的计划
- 状态：已确认
- 根目录使用 `ref_mv/` 存放本项目联合代码，使用 `third_party/ref_gaussian/` 与 `third_party/mvinverse/` 存放可修改的上游开发副本；`configs/` 只存放正式入口需要的最小配置。本轮不新增实验脚本或自动化测试。
- `third_party/UPSTREAMS.md` 记录两个副本的来源、基准 commit 和本地修改清单；原始 `/home/disk9/wsq/ENVS/ref-gaussian` 与 `/home/disk9/wsq/ENVS/mvinverse` 不做任何修改。
- 根目录 `train.py` 作为唯一正式联合训练入口，避免从不同上游子目录启动造成导入和相对路径混乱。

## D-015：重新打开 Ref 训练范围与相关视角采样

- 日期：2026-10-19
- 状态：初版原则已确认（2026-10-20）
- 初版不额外冻结 Ref-Gaussian，也不关闭或重写原 densification/pruning；尽量沿用 Ref 原训练循环、optimizer 和 stage schedule。
- 新增 Gaussian feature 只做必要的最小接入：随已有 Gaussian 一起 clone/split/prune，不能因新增 feature 改造出第二套 topology 流程。
- 训练入口仍需兼容两条流程：完整训练 Ref 后从 surfel saved iteration 启动联合训练；以及完成 `render_initial` 后直接进入联合 surfel 阶段。
- `N>1` 时采用随机 anchor 加预计算 top-K 相机邻居采样；邻居表只保存相机索引，不复制图像。全部视角 RGB loss 仍取平均。

## D-016：首版保持 Ref 存储格式和主训练循环

- 日期：2026-10-20
- 状态：已确认
- 首版不修改 Ref 的 PLY 字段以及 `capture()/restore()` tuple。加载完整 saved iteration、执行原 `training_setup()` 后，再以可选参数组加入 `gs_feature`；新增 feature 和 patch mapping 单独保存。
- joint surfel step 接入 Ref 原 `train.py` 循环，不另写一套 stage、loss、densification、mesh 更新和保存调度。
- 多视角反传后，只用第二次正常 `render_surfel()` 的各视角输出逐一累计原 densification 统计，再执行一次原 densify/prune；第一次仅提取 GS feature 的渲染不参与该统计。因平均 loss 会把每个视角的屏幕空间梯度缩小 `1/N`，统计前只将该临时梯度乘回 `N`，保持原阈值量纲，不改变参数的平均梯度。
- “加载 Ref checkpoint”在首版中指完整 saved iteration（PLY、环境贴图以及需要时的 mesh），不以单独 `chkpnt*.pth` 代替。当前上游 `restore()` 没有恢复 Adam state，首版不为续接 Adam 动量扩展其格式。

## D-017：冻结首轮实现方案并分离输入输出目录

- 日期：2026-10-20
- 修订：2026-10-23，删除不必要的两套启动模式，统一为 `render_surfel -> joint_surfel` 替换规则
- 状态：已确认
- `docs/IMPLEMENTATION_PLAN.md` 冻结为首轮实现依据；除 checkpoint 路径、输出目录、两个新增学习率、邻居 K 和正式 N 等运行参数外，不在编码阶段临时改变模型连接、loss、冻结范围或 renderer 公式。
- 不实现 `saved-surfel`/`after-initial` 两套模式或额外状态机。唯一切换规则是：原 Ref 循环选择 `render_surfel` 时改走 `joint_surfel`，`render_initial` 与 `render_volume` 不变。
- 使用入口只有参数差异：可以加载已经跑过 surfel 的完整 Ref saved iteration 后直接 joint；也可以从头跑 initial，并由训练命令设置 `volume_render_until_iter=0`，使 initial 后自然进入 joint surfel。代码不专门控制或重写 volume stage。
- Ref 输入 saved iteration 与 joint 输出目录必须分离，联合训练不得覆盖基线结果。上游训练期间定期渲图、计算 PSNR 和保存图像的逻辑，在 joint 阶段也必须使用 conditioned renderer。
- MVInverse 显式 `requires_grad_(False)` 且保持 `eval()`；Ref 不额外冻结。
- 本轮只负责生产代码实现，不新增自动化测试、实验脚本、短程训练、额外评估或观测日志，也不为测试便利改造生产代码。代码完成后的训练和实验由用户另行安排。
- 上游已有的 `testing_iterations`、`getTestCameras()` 等命名、调用位置和行为原样保留，不另造一套训练外评估概念或重命名。
- joint 状态固定保存为 `point_cloud/iteration_<I>/joint.pt`；仅在用户显式提供 `joint_checkpoint` 时恢复，否则创建新的 joint 参数，不根据文件是否存在猜测续训意图。
- 2026-10-23 过度实现审查后，首轮不创建 config/loaders/trainer/checkpoint 分层，不增加 MV token 统计 side-channel、复杂 checkpoint 元数据、额外测试相机分组和额外计数；联合逻辑集中在 `ref_mv/joint.py`，只保留跑通闭环所需接口。

## D-018：从 Ref 20000 启动 joint 时固定 Gaussian topology

- 日期：2026-10-27
- 状态：已确认
- 项目默认工作流是先完成 gardenspheres 原始 Ref 20000 轮训练，再从该 saved iteration 启动 joint；joint 不继续执行原默认值 25000 所隐含的额外 densification。
- 开发副本将 `densify_until_iter` 默认值设为 20000。原始 Ref 的判断为 `iteration < densify_until_iter`，因此从 20000 saved iteration 加载后 topology 保持固定。
- 从头训练 Ref 时仍完整保留 20000 轮之前的原 densify/clone/split/prune 流程；此决定不是关闭 Ref densification。
- `HAS_RESET0` 改为每轮在 densification 判断之前初始化，避免直接从 20000 或更晚 iteration 加载时依赖旧循环状态。
- 原始上游目录不修改；改动仅存在于 `third_party/ref_gaussian/` 开发副本。

## D-019：文档、方案和记忆采用日期化留痕与归档

- 日期：2026-10-27
- 状态：已确认
- 讨论、方案、阶段状态和记忆不得因出现新版而删除；旧版保留原文并按日期归档，以便沿历史记录回溯设计与实现问题。
- `docs/IMPLEMENTATION_PLAN.md` 改为唯一方案索引；当前方案正文放在 `docs/plans/YYYY-MM-DD-topic.md`，被替代方案放在 `docs/archive/plans/`。
- `docs/STATUS.md` 仍是简短的当前快照，但阶段切换前保存到 `docs/archive/status/`。`docs/DECISIONS.md` 采用追加式修订，重大整理前可保存决定快照。
- 短期和长期记忆继续分层；旧记忆进入 `docs/memory/archive/`，不得静默覆盖。长期记忆按日期追加，失效内容通过新记录说明。
- 本决定只替代 D-003、D-005 和 D-017 中“当前文件可直接原地更新”的文档管理含义，不改变其中的代码结构、训练边界和已确认实现方案。


## 2026-12-03 Codex 聊天中的 WSL 文件链接

在 Codex 聊天中引用本地 WSL 仓库的文档或代码时，使用正斜杠 UNC 绝对路径，例如 `[joint.py](//wsl.localhost/Ubuntu-24.04/home/likethis/ref-mv/ref_mv/joint.py)`。该格式直接链接 WSL 原文件。 文档链接已由用户验证。


## D-020：对注入 MVInverse 的 patch token 残差加弱正则

- 日期 2026-12-04
- 状态 已确认
- Ref-MV 在 D-007 的残差注入路径上新增均方正则，约束 `gs_tokens` 偏离零的幅度。该项是本项目新增实验设置，作用于 `gs` 和 `coord` 的共同投影输出。
- 权重默认 `1e-3`，可设为零做对照。默认值是首轮实验设置，实际占比和训练效果待验证。参数和 TensorBoard 指标见 [运行配置](../configs/README.md#patch-token-残差正则)。

## D-021：实验脚本按日期留档

- 2026-12-12 确认。项目实验入口集中在 scripts/experiments/，新实验按日期创建脚本，开头标明目的、数据集和条件，每组命令关联对照与输出。见[登记模板](../scripts/experiments/README.md)。
- MR/AMR 监督、漫反射统一和解码头微调属于研究规划，尚未实施。

## D-022：同日实验共用一个脚本（细化 D-021）

- 2026-12-12 确认。仅在规划具体实验时查找当天脚本，没有才创建。名称标注日期，不绑定数据集或条件。
- 当天新增实验时，在原文件中注释旧组的执行部分并保留记录，末尾追加新组说明和命令。见[实验块模板](../scripts/experiments/README.md)。

## D-023：冻结三维观测置信度计算

- 2026-12-17 确认[方向先验权重 1.1 的评分方案](plans/2026-12-17-observation-confidence-frozen.md)。仅冻结评分与有效性掩码。特征调制、残差上限、损失与训练策略尚未确认，D-020 保持不变。

## D-024：Coord Joint 静态 Patch 置信度初版

- 2026-12-17 确认[接入方案](plans/2026-12-17-static-patch-confidence.md)。沿用 D-023，首次 Joint 更新前生成固定 14×14 池化权重，缓存随 Joint 权重保存。Coord 仍查询实时深度。只调制送入 MVInverse 的残差，D-020 仍约束加权前 gs_tokens。不新增损失或硬上限。待实现。
