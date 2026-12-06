# PSCI 实验 Notebook

日常使用 00～06，另有021原网络对照、022局部特征实验、023分序列实验和024联合实验，共11本 Notebook 和一个 `config.json`。02 和 06 共用同目录 `clinical_association.py` 读取新增临床字段；022～024已将所需定义写入各自Notebook。训练参数写在各本前面的参数单元里，模型和结果保存为 PT、joblib、NPZ 和 CSV。

| Notebook | 作用 | 建议运行位置 |
| --- | --- | --- |
| 00 数据准备 | Excel 匹配、影像检查、四层缓存与患者分组 | 完整数据电脑 |
| 01 影像组学 | 二维特征提取、影像组学及临床融合对照 | 完整数据电脑，CPU 即可 |
| 02 ResNet 分类 | 当前 ResNet50、临床对照、临床融合 | 算力机 |
| 021 原 ResNet 对照 | 原网络结构、全主干训练、原网络临床融合 | 算力机 |
| 022 病灶局部特征 | 全图与标注区域影像特征汇总，再与Clinical7融合 | 算力机 |
| 023 分序列特征 | 共享ResNet分别编码三序列，再与Clinical7融合 | 算力机 |
| 024 局部与分序列联合 | 每种序列内汇总全图和标注区域特征，再融合三序列及Clinical7 | 算力机 |
| 03 消融实验 | 三种单序列、去病灶、去注意力 | 算力机 |
| 04 可解释性 | 折外病例的 Grad-CAM 与四层权重 | 算力机 |
| 05 自动勾画 | 二维 U-Net、四层 Dice、自动 mask | 完整数据电脑，NVIDIA GPU |
| 06 测试与对比 | 直接读取各组结果，统一时间测试 | 算力机 |

## 怎么开始

1. 在 `config.json` 填写 Excel、患者目录、缓存和清单路径。相对路径以 Notebook 所在文件夹为起点；各电脑的数据路径可以不同。
2. 本次分类保留原图尺寸。先在完整数据电脑运行00：`REBUILD_DATA=True`、`UPDATE_COHORT=False`，从原始NIfTI重建缓存，沿用已有患者和折号。原图是512×512，缓存就保存512×512；旧224缓存不能恢复丢失的细节。完成后确认打印的实际尺寸。
3. 把新的 `resnet50_manual_cache.npz` 和配套的 `cohort.csv` 上传到算力机，路径仍使用现有 `config.json` 中的位置。云端只做分类不需要Excel和完整影像，也不用删除outputs目录。
4. 02 默认复用 `results/resnet/development_oof.csv`，训练 Clinical5、Clinical7 和各自的融合模型。需要从头训练 ResNet 时设 `RUN_TRAINING=True`。影像训练每批16位患者，每折完整训练30轮后恢复留出AUC最高的权重，最终模型按五折最佳轮数中位数训练。启用影像训练时，`RESTART=True` 会覆盖同名影像训练输出。
5. 训练完成后，使用更新后的04做解释；开发阶段方案确定后再用06进行时间测试。两本会按权重中的设置做输入标准化，不用另加一次处理。


03和021保留此前的训练算法，新增022～024时没有修改它们。它们的缓存读取已支持实际尺寸，但尚未同步02的最新训练策略和标准化。后续做当前02的消融时，需要先同步03，才能将差异归因于被移除的模块。021的内部选轮数流程与当前02也不同。

## 022～024的Clinical7实验

022在ResNet空间特征图上按三个标注区域加权汇总，再与全图特征融合；023让T1、T2、DWI分别经过同一个共享ResNet，再融合序列特征。024组合两种方法：在每种序列内部融合全图与三个标注区域，再融合三种序列；三种序列均使用完整的三个标注通道。三本都保留原mask形态分支、四层注意力、256+64维分类输入，以及02的增强、损失、batch 16、完整30轮和最佳轮选择方法。

当前022、023及新024均从第1轮小学习率微调全部主干卷积。AdamW按主干5e-6、后续模块5e-4两组学习率更新，BatchNorm参数及统计量固定，训练时重算主干中间特征以节省显存。最终模型仍按五折最佳轮数中位数，在全部开发患者上重新训练。024的组合方式及各模块作用已写在Notebook配文中。

将所需Notebook放到算力机上与02同级的位置，保留现有配置、缓存和清单，以及 `results/resnet` 中的 `development_metrics.csv`、`clinical_development_metrics.csv`、`clinical_development_oof.csv`、`clinical_models.joblib`。不需要重建缓存。重启内核后分别从上向下运行；默认 `RUN_TRAINING=True`、`RUN_CLINICAL=True`、`RESTART=True`，只覆盖各自实验目录。

Clinical7对照直接复用02保存的模型和OOF。新融合模型仍使用02的七项临床变量和逻辑回归流程；其阈值固定为02已保存的ResNet_Clinical7阈值，纯影像阈值也读取02原值，三本均不重新计算Youden。各次运行之间保留同一份02结果和患者清单。每本末尾的 `development_comparison.csv` 比较Clinical7、02融合和本实验融合的FN、FP及纠正/新增错误人数。

024还会读取022、023各自的 `clinical_development_oof.csv`，在相同固定阈值下加入比较表。患者、结局和折号须一致；文件缺失或队列不一致时会提示并跳过，不影响024训练。请使用当前微调版022、023的结果，判断联合结构是否比单项结构更有效；024无需读取或拼接它们的模型权重。

时间测试默认关闭。方案确定后，在各自参数单元设置 `RUN_TRAINING=False`、`RUN_CLINICAL=False`、`RUN_VALIDATION=True`，运行本Notebook导出对应网络的 `validation_predictions.csv`。在06的 `EXTRA_PREDICTION_FILES` 中加入已导出的文件路径即可统一比较：

```python
EXTRA_PREDICTION_FILES = [
    RESULTS / "resnet_roi_clinical7" / "validation_predictions.csv",
    RESULTS / "resnet_sequences_clinical7" / "validation_predictions.csv",
    RESULTS / "resnet_roi_sequences_clinical7" / "validation_predictions.csv",
]
```

新网络的PT由各自Notebook加载，06通过已有CSV入口接收预测；不要把新权重交给04/06目前的原网络加载器。022～024的代码在本机仅做静态核查，训练效果和实际显存需在算力机确认。

## 文件放在哪里

```text
results/
  resnet/         model.pt、clinical_models.joblib、五折权重、开发集预测
  resnet_original/ 021的原网络权重、临床融合、开发指标和逐轮训练记录
  resnet_roi_clinical7/ 022的局部特征网络、Clinical7融合和比较结果
  resnet_sequences_clinical7/ 023的分序列网络、Clinical7融合和比较结果
  resnet_roi_sequences_clinical7/ 024的联合网络、Clinical7融合和比较结果
  ablation/       t1、t2、dwi、no_mask、no_attention 各自一个文件夹
  radiomics/      features.csv、models.joblib、开发集指标
  segmentation/  五折权重、validation_masks.npz、validation_dice.csv
  reports/        06 生成的预测、指标和图
```

在保存 01 模型时的 scikit-learn 环境中，使用与 06 相同的患者清单及配套的 `features.csv` 和 `models.joblib`，运行 `python export_radiomics_validation.py`。将导出的 `results/radiomics/validation_predictions.csv` 放到算力机的同名目录。06 默认把两组影像组学预测纳入 `results/reports/clinical7_radiomics_comparison/`，沿用已保存阈值。复查完整实验时，可在 06 设 `FOCUSED_COMPARISON=False`。如需自动 mask 对照，使用 05 导出的 `segmentation/validation_masks.npz` 和 `segmentation/validation_dice.csv`。

02 的临床结果仍写在 `results/resnet`。启用影像重训时，若覆盖旧模型期间中断，保持 `RESTART=True` 重跑，避免混入旧折结果。03默认复用已完成的折。05每轮保存，可从上一轮继续。

权重保存训练时的输入尺寸；06遇到旧224权重与新512缓存不匹配时会提示并跳过。05导出的自动mask也改为读取分类缓存尺寸：如果已有U-Net权重，只需使用新缓存重新运行测试预测、导出 `validation_masks.npz`，无需因分类尺寸变化重训分割模型。

## 数据与模型说明

- MoCA ≤22 定义结局，缺失特征在训练折内填补。Clinical5 保留原五项，Clinical7 增加 Fazekas 评分和糖尿病。Fazekas 是结构化 MRI 评分。
- 沿用时间分组；全部患者只有选定四层有标注。分割和影像组学只使用这四层。
- 分类缓存保留各序列四层的1%～99.5%分位归一化，保存0～1影像和0/1标签，不做空间缩放。患者矩阵尺寸不一致时00会指出具体患者，便于核对。
- 02在数据增强后、ResNet入口处加入ImageNet均值/标准差处理，仅作用于影像。ResNet主干和BatchNorm仍固定，病灶分支和分类部分继续训练。是否使用标准化随现有PT权重保存，不新增JSON。
- 02记录了本次调整前的最新成绩：影像AUC 0.739680、准确率69.6552%；临床融合AUC 0.793981、准确率73.1034%。新输入设置尚未训练验证，两项同时调整，结果变化不能单独归因于标准化或分辨率。
- 05 使用直接写在 Notebook 中的二维 U-Net，不再运行 nnU-Net。仍需人工选层，不代表整套检查全自动。
- 影像组学二维形状按像素单位计算；分割 Dice 在工作网格上计算。不把它们当成全病灶体积或毫米距离。
- 临床融合的开发结果为一轮折外融合，完整效果由独立时间测试评价。开发调参完成后再看时间测试结果。

## 更新代码与依赖

更新时替换对应Notebook，保留同级 `config.json`，确认它指向重建后的缓存即可。新增的022～024放到同一目录，仍共用一个配置文件。旧版代码位于项目旁的 `1117_旧文件_20261120`。

当前网络的权重格式与旧版不同，不能直接把旧 PT 文件改名使用。旧实验的测试预测可以作为 CSV 加入 06；需要哪些列，06 里有说明。新网络和新的 U-Net 需要各自训练。

共同依赖：numpy、pandas、scipy、scikit-learn、matplotlib、joblib、Jupyter。00/01/05 读取原影像需要 nibabel；00 读取 Excel 需要 openpyxl。01 提取特征使用 MIRP 2.5.0（支持 Python 3.12）及其依赖 scikit-image；在 Notebook 中执行 `%pip install "mirp==2.5.0"` 后重启内核。强度和纹理由 MIRP 计算，二维形状由 scikit-image 计算；换库后需重新提取特征并训练01，06的文件路径保持不变。02～06 的神经网络部分需要配套的 PyTorch/torchvision。使用当前代码的 AMP 接口需要 PyTorch 2.3 或更新版本；scikit-learn 需支持 `keep_empty_features`（1.2 或更新），pandas 需支持混合日期解析（2.0 或更新）。异地读取 joblib 模型时，两端 scikit-learn 版本尽量一致。

本次在本机仅检查源码和 Notebook 结构，没有安装依赖或执行数据处理、训练、测试集评估。

## Clinical7 与论文关联分析

02 默认使用保存在 `results/resnet/development_oof.csv` 的影像折外概率。02 和 06 从清单读取 `fazekas`、`diabetes`；旧清单缺列时，从配置指定的 Excel 按 MR 匹配。Excel 的默认表头为 `Fazekas` 和 `糖尿病`，可在 `config.json` 的 `columns` 中用 `fazekas` 和 `diabetes` 覆盖。Fazekas 按 0～3 级编码，糖尿病编码为有=1、无=0，保留原有缺失。

在含有患者清单的环境运行以下命令。脚本只对清单标记为 `development` 的患者做统计，使用 `pandas`、`numpy`、`scipy` 和 `statsmodels` 0.14 或以上版本，旧清单查 Excel 时还需要 `openpyxl`。

```bash
python clinical_association.py
```

如果算力机只接收清单和缓存，可以从有 Excel 的环境另存一份补齐新增字段的清单。将新清单和原缓存放在算力机，并将 `config.json` 中的 `cohort_path` 指向新清单。

```bash
python clinical_association.py --export-cohort outputs/cohort_clinical7.csv
```

| `results/clinical_association/` 下的结果 | 论文可报告内容 |
| --- | --- |
| `univariate_moca.csv` | 各变量非缺失人数、缺失数、与表中 MoCA 总分的关联。连续和有序变量用 Spearman ρ，糖尿病用 Mann–Whitney U 和秩二列相关。提供双侧 P 值和 Benjamini–Hochberg 校正 P 值。 |
| `adjusted_odds_ratios.csv` | 以 MoCA ≤22 为结局，在七项均非缺失的患者中同时纳入七个变量，报告各变量的调整 OR、95% CI、效应单位和完整病例数。 |

论文可说明，Clinical7 扩展自既有 Clinical5。年龄、教育年限和 NIHSS 分别反映人口学差异、认知储备及卒中严重程度。同型半胱氨酸和尿酸是既有基线中的生化指标，已有卒中队列研究考察其与认知的关系。Fazekas 反映白质高信号负担，糖尿病代表代谢合并症，两项均有卒中后认知障碍的文献依据，并在本项目开发阶段作为候选进行了探索。报告七项的关联估计和缺失情况，同时用 02 的同队列、同折对照及 06 的时间验证衡量 Clinical7 的预测增量。关联 P 值用于描述证据强度，变量组合来自基线延续、临床依据和开发阶段探索。

参考文献：[AHA/ASA 科学声明](https://doi.org/10.1161/STR.0000000000000430)、[白质高信号及糖尿病的荟萃分析](https://pubmed.ncbi.nlm.nih.gov/38101426/)、[同型半胱氨酸队列研究](https://pubmed.ncbi.nlm.nih.gov/34277686/)、[尿酸队列研究](https://pubmed.ncbi.nlm.nih.gov/32485287/)。

## 筛查数据与准备重标

`07_数据筛查.py` 是独立的复核脚本，直接读取原始NIfTI，不导入项目脚本、不训练模型、不改原始文件。沿用同级 `config.json`，在有完整数据的电脑上运行，CPU即可。依赖是现有的numpy、pandas、scipy、nibabel、matplotlib；核对Excel时还需要openpyxl。

在脚本所在目录打开终端执行：

```bash
python 07_数据筛查.py
```

也可在同目录的Jupyter代码单元运行 `%run 07_数据筛查.py`。默认检查开发集，结果写到 `results/data_review/development`。双击其中的 `index.html` 看清单并打开每例图片，不需要启动网页服务。

| 输出 | 用途 |
| --- | --- |
| `quality_screening.csv` | 按复核优先级排序，列出文件、网格、取层、标注及强度疑点和源文件位置 |
| `figures/*_detail.png` | 上三行三序列原图，下三行标签1/2/3轮廓；不显示结局和预测 |
| `figures/*_overview.png` | T1各层总览，标明实际选中的四层，帮助核对Excel起始层 |
| `review_notes.csv` | 人工填写确认的问题、处理方式、复核者和备注；重复运行不会覆盖此文件 |
| `model_review.csv` | 单独列出开发集预测与结局不一致程度，供影像复核后分析，不参与质量排序 |

如果训练在算力机，只需把本次 `results/resnet/development_oof.csv` 和 `development_metrics.csv` 复制到数据电脑对应位置，就能生成模型疑难病例表。不需要复制权重；没有这两个结果文件，也可以做影像筛查。有OOF但没有指标文件时，仅列概率，不按默认阈值判断预测对错。

P1表示文件、空间网格或来源问题应优先核对；P2是启发式疑点；P3仅作记录；P4表示未触发规则。空标注、≤3像素连通域和四层之外有标注都不能直接认定错误。空间矩阵相近也不能证明实际配准正确；模糊、漏标、边界及标签语义仍需人工看原图。标签编号没有被擅自解释为某种病变。

默认输出全部开发患者的图片，包括未触发规则者。图像沿原始体素轴显示，不能直接当作标准放射学左右方向；空间网格不一致时不叠加标注。显示窗沿用四层1%～99.5%分位数。更多于32层时，T1总览采样显示并保留选定层及邻层。其他层没有轮廓不等于无病灶：本项目只要求选定四层完成标注。

若只想先看清单，使用 `python 07_数据筛查.py --no-figures`。按同一套影像规则检查全部患者，可运行 `python 07_数据筛查.py --scope all`，输出位于 `results/data_review/all`；脚本始终不读取时间测试集的预测。模型预测错误不能作为更改MoCA、重画病灶或删除患者的依据，重标应依据原始影像和标注规则。不要根据测试表现决定修哪些病例。

重标后保留原始标注备份及人工复核记录，再用00重建缓存。只改mask时保持 `UPDATE_COHORT=False`；确认Excel取层或源记录也需纠正时，先记录改动，再更新清单并核对患者分组。之后重新训练受影响的分类、影像组学或分割实验。脚本不会自动执行这些步骤。

重复运行会更新自动清单、页面及同名图片，保留人工记录。如果队列成员或顺序改变，需按MR核对并补充人工记录。单例读取失败会写进清单并继续检查；只有根路径、配置、队列结构等整体问题会停止。完整数据未在本机，当前仅做了源码静态核查。

实现参考：[NiBabel数组读取](https://nipy.org/nibabel/images_and_memory.html)、[体素坐标与空间矩阵](https://nipy.org/nibabel/coordinate_systems.html)、[数据泄漏与独立测试](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)。
