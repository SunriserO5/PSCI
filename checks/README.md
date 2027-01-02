# 代码检查

在原算力环境的仓库根目录运行 `python -m checks.check_study02`。使用合成张量及小型假表检查基线编号映射、患者顺序、缓存跳过、折外融合、六项消融、平均池化、Grad-CAM 和评分开关。不读取病例，不拟合网络，不启动服务。

legacy 保留既有研究的检查脚本，仅用于排查历史依赖。运行示例为 `python -m checks.legacy.check_study08`。

在数据端研究环境执行 `python -m checks.check_external_updates`。使用临时目录、合成病例及模拟的模型输出，核对插入小编号、旧结果迁移、缺表和缺目录、重复运行、临床修订、单类子组、封存和评分开关。不会调用实际 MIRP、训练或 GPU 推理。
