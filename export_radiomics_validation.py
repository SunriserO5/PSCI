"""Export time-validation probabilities from saved radiomics models."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


RADIOMICS_MODELS = ("Radiomics", "Radiomics_Clinical5")


def predict_radiomics(test, folder):
    features = pd.read_csv(folder / "features.csv", dtype={"mr": str}).set_index("mr")
    if not features.index.is_unique or not set(test.mr) <= set(features.index):
        raise ValueError("影像组学特征缺少时间验证患者或包含重复MR。")
    features = features.loc[test.mr]
    if "label" in features and not np.array_equal(features.label, test.label):
        raise ValueError("影像组学特征表的结局与时间验证清单不同。")
    if "split" in features and not features.split.eq("validation").all():
        raise ValueError("影像组学特征表的时间分组与患者清单不同。")

    oof_path = folder / "development_oof.csv"
    if oof_path.is_file():
        developed = pd.read_csv(oof_path, usecols=["mr"], dtype={"mr": str})
        if set(developed.mr) & set(test.mr):
            raise ValueError("影像组学开发集患者出现在时间验证队列中。")

    values = test.set_index("mr").join(features.drop(columns=["label", "split"], errors="ignore"))
    values = values.replace([np.inf, -np.inf], np.nan)
    model_file = folder / "models.joblib"
    try:
        models = joblib.load(model_file)
    except (AttributeError, ImportError) as exc:
        raise RuntimeError(
            f"无法读取影像组学模型 {model_file}。请在保存该文件时使用的scikit-learn环境里运行导出。"
        ) from exc

    metadata = None
    for name, saved in models.items():
        if isinstance(saved, dict):
            model, columns, threshold = saved["model"], saved["features"], saved["threshold"]
        else:
            # 历史工作流将字段和阈值一起保存在单独的元数据文件里。
            if metadata is None:
                metadata = json.loads((folder / "model_meta.json").read_text(encoding="utf-8"))
            model, columns, threshold = saved, metadata[name]["features"], metadata[name]["threshold"]
        threshold = float(threshold)
        if not 0 <= threshold <= 1:
            raise ValueError(f"{name}已保存的阈值应在0～1之间。")
        missing = set(columns) - set(values.columns)
        if missing:
            raise ValueError(f"{name}缺少模型输入字段：{', '.join(sorted(missing)[:5])}")
        probability = model.predict_proba(values[columns])[:, 1]
        if not np.isfinite(probability).all() or not ((0 <= probability) & (probability <= 1)).all():
            raise ValueError(f"{name}的时间验证概率无效。")
        yield name, probability, threshold


def main():
    parser = argparse.ArgumentParser(description="使用已训练的传统影像组学模型导出时间验证预测。")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    args = parser.parse_args()
    config = args.config.expanduser().resolve()
    settings = json.loads(config.read_text(encoding="utf-8"))
    cohort_path = config.parent / Path(settings["cohort_path"]).expanduser()
    folder = config.parent / Path(settings["results_dir"]).expanduser() / "radiomics"

    cases = pd.read_csv(cohort_path, dtype={"mr": str})
    if not cases.mr.is_unique or cases.mr.isna().any() or not set(cases.split) <= {"development", "validation"}:
        raise ValueError("患者清单的MR编号或时间分组无效。")
    test = cases.loc[cases.split.eq("validation")].reset_index(drop=True)
    if set(test.label) != {0, 1}:
        raise ValueError("时间验证队列需要同时包含两类结局。")

    tables = []
    for name, probability, threshold in predict_radiomics(test, folder):
        if name in RADIOMICS_MODELS:
            tables.append(test[["mr", "label"]].assign(model=name, probability=probability, threshold=threshold))
    if len(tables) != len(RADIOMICS_MODELS):
        raise ValueError("请使用包含Radiomics和Radiomics_Clinical5的影像组学模型。")
    output = folder / "validation_predictions.csv"
    temporary = output.with_suffix(".csv.tmp")
    pd.concat(tables, ignore_index=True).to_csv(temporary, index=False)
    temporary.replace(output)
    print(f"已导出 {len(test)} 位时间验证患者的影像组学预测：{output}")


if __name__ == "__main__":
    main()
