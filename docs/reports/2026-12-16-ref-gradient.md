# 两张照片都建议调低金属度时，方向对吗？

[图文报告](file:///F:/wsl/docs/2026-12-16-ref-gradient.html) · [逐帧统计](file:///F:/wsl/docs/2026-12-16-ref-gradient.csv)

仅测材质图上的 RGB 梯度。原版 Ref 20k 直接换入 MVInverse 的 M、R 时，车身近处高金属区域的配对点中，主相机建议正确率 21.3%，保留两边意见相同的点后为 9.85%。不据此判断训练参数更新或渲染方程本身的对错。

2026-12-16 在 WSL 主仓 5083aa4，Ref b2419ae，MVInverse 5173880，已有文档及未跟踪内容。具体 12 个权重目录列在图文报告。旧配置没有 surfel_diffuse_albedo 属性，按渲染器逻辑缺省为 False。单球 0.3 组缺少 point_cloud.ply，改为 0.75。实际使用 gradcap1216b.py 和 grad_single1216.py，以下合并版仅整理上述选择。使用新工作目录复测，已有 npz、csv 会跳过，图文报告生成会覆盖同名文件。

```bash
source scripts/env.sh
export HF_HUB_OFFLINE=1
for name in gradcapture_final1216 gradstat1216 gradcheck1216 gradreport1216; do
  "$REF_MV_PYTHON" "ai-workspace/$name.py"
done
```

统计脚本要求 248 份 npz。sumgrad1216.py 按有效像素合并。CSV 中 ref、mv、joint 对应原始、换入、联合训练后，sh、env 对应两种漫反射。tol=0.01 为主表。active 为单图有效数，correct 为其中方向正确数。paired、pc 为配对有效及主图正确数，agree、ac 为意见相同及其中主图正确数，bothcorrect 为同向且双方正确数。step 为等幅 0.001 更新的误差变化总和，除以 N 得均值。raw 为乘 0.001 并限幅 0.001 的梯度步。loss 和 lossafter 是整图同时调 M、R 的损失，在各区域行重复。
