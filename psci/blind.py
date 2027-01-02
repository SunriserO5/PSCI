"""仅推理。无需外院工作簿，禁止在外院上拟合任何步骤。"""
import joblib
import pandas as pd

from .core import (BLIND, DATA, FIT, NAMES, check_independence, cohort, digest,
                   prediction_vector, read, require, write)
from .fusion import check_lock, inputs
from .radiomics import read_features


def blind_spec(*, scoring_copy=False):
    if scoring_copy:
        # 数据管理端只需模型锁和盲态结果，避免传回权重及开发患者级预测。
        from .core import P, code_id
        study = read(FIT / "lock.json")["study"]
        require(study["protocol"] == P and study["models"] == NAMES
                and study["code"] == code_id(*study["code"])
                and study["home"] == digest(DATA / "home" / "manifest.json"),
                "数据管理端协议、程序或本院清单与原模型不一致")
    else:
        check_lock()
    check_independence()
    return {"lock": digest(FIT / "lock.json"),
            "external": digest(DATA / "external" / "manifest.json"),
            "features": digest(DATA / "external" / "radiomics.json")}


def verify_predictions(*, scoring_copy=False):
    rec = read(BLIND / "sealed.json")
    path = BLIND / "predictions.csv"
    require(rec["source"] == blind_spec(scoring_copy=scoring_copy)
            and rec["predictions"] == digest(path), "盲态结果或来源发生变化")
    pred = pd.read_csv(path, float_precision="round_trip")
    require(list(pred.columns) == ["id", "model", "probability", "threshold"], "盲态预测格式错误")
    ext = cohort("external")
    require(set(pred.model) == set(NAMES) and not pred.duplicated(["id", "model"]).any(),
            "模型不完整或患者重复")
    for _, group in pred.groupby("model"):
        require(set(group.id) == set(ext.id) and group.threshold.nunique() == 1, "各组患者或阈值不一致")
        prediction_vector(group.probability, len(ext))
    return pred


def predict_blind():
    if (BLIND / "sealed.json").exists():
        return verify_predictions()
    spec = blind_spec()
    cases, x, m = cohort("external", arrays=True)
    bundle = joblib.load(FIT / "final.joblib")
    require(bundle["train_ids"] == cohort("home").id.tolist()
            and not set(cases.id) & set(bundle["train_ids"]), "训练名单不匹配或存在患者交叉")
    rad = read_features("external", cases, bundle["rad_cols"])
    from .network import predict_external
    scores = predict_external(x, m)
    outputs = []
    for key in NAMES:
        model = bundle["models"][key]
        if key == "M3":
            p = scores["attention"]
        else:
            values = inputs(key, cases, rad, scores)
            require(values.columns.tolist() == model["columns"], f"{key} 特征不匹配")
            p = model["model"].predict_proba(values)[:, 1]
        outputs.append(pd.DataFrame({"id": cases.id, "model": key,
                                    "probability": prediction_vector(p, len(cases)),
                                    "threshold": model["threshold"]}))
    BLIND.mkdir(parents=True, exist_ok=True)
    path = BLIND / "predictions.csv"
    pd.concat(outputs, ignore_index=True).to_csv(path, index=False)
    write(BLIND / "sealed.json", {"source": spec, "predictions": digest(path)})
    return verify_predictions()
