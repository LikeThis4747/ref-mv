# tests

## D-024 静态置信度

在仓库根目录执行以下命令。测试使用合成几何与临时状态，不读取已有模型、数据集或 CUDA。

```bash
source scripts/env.sh
"$REF_MV_PYTHON" -m unittest discover -s tests -p test_patch_confidence.py -v
```

## 早期阶段记录

本轮实现不新增自动化测试，也不为测试便利修改生产代码。本目录暂不扩展；代码完成后的运行与验证由用户另行安排。
