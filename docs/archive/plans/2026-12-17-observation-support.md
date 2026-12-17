# 多视角观测置信度 · 首轮修订

替代[初版](2026-12-17-observation-confidence.md)的最大值聚合。新增候选（非基线已有），仅用于离线诊断。

对所有 N 个训练相机求平均，不可见贡献为零。沿用初版投影与可见性筛选。对可见点，取正向余弦的四次方，乘以 1 / (1 + (d/9)⁶)。平均值除以 0.2 后截断到 [0,1]。重复整套相机不改变分数，局部相机密度仍有影响。距离尺度按 Car 近远分区选取，尚未跨场景标定。GT 仅用于评估。

主仓 d075c27，Ref b2419ae，MVInverse 5173880。保留本地草稿与临时文件。使用 20261126_210705 单球和 20261211_173524 Car 的 Ref 20k，未训练。运行环境为 WSL 主仓，先 source scripts/env.sh。

```bash
/home/likethis/miniconda3/envs/ref-mv/bin/python -u ai-workspace/obs_support.py output/*/20261126_210705* ai-workspace/support_single --views 0125 0129 0133 0137 0141 0145 0149 0153 0157 0161 0165 0169 0173 0177 0181 0185 0189 0193 0197 --d0 9
/home/likethis/miniconda3/envs/ref-mv/bin/python -u ai-workspace/obs_support.py output/*/20261211_173524* ai-workspace/support_car --views 0001 0005 0009 0013 0017 0021 0025 0029 0033 0037 0041 0045 0049 0053 0057 0061 0065 0069 0073 0077 --d0 9
"$REF_MV_PYTHON" ai-workspace/check_support.py
"$REF_MV_PYTHON" ai-workspace/plot_support.py
```

脚本与数据在本地 ai-workspace，图为 support_1217.png。重跑请换新目录并同步调整统计和绘图路径。每四帧取一帧，GT 有效、覆盖率大于 0.9，分区内缩两像素后按像素汇总。球 145 以世界 Z=0.37623 分界。Car 用深度小于 9 且金属度大于 0.8 近似车身，深度大于 10 且金属度小于 0.1 近似远景。

单球 19/19 帧下半球低于上半球，均分 0.230 对 0.815。Car 20/20 帧远景低于车身，均分 0.012 对 0.400。车身分数偏低，缺少有效 GT 的背景未评估。未验证材质改善，暂不直接用作特征乘数。
