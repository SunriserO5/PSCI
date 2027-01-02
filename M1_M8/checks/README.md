# 代码检查

从 M1_M8 根目录在原算力环境运行 `python -m checks.check_study02`。使用合成张量及小型假表检查基线编号映射、患者顺序、缓存跳过、折外融合、六项消融、平均池化、Grad-CAM 和评分开关。不读取病例，不拟合网络，不启动服务。

legacy 保留既有研究的检查脚本，仅用于排查历史依赖。运行示例为 `python -m checks.legacy.check_study08`。
