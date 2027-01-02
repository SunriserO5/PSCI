"""06 外院推理与评分。评分端不导入 torch。预测完成并封存之后才允许读取结局。"""
import numpy as np
import pandas as pd

from .baseline import (BASE, DEST, NAMES, THRESHOLD, final_bundle, masks_for, source_mode)
from .core import (ALL, BLIND, CFG, DATA, FIT, P, PRIVATE, REPORT, bind, check_independence,
                   code_id, cohort, digest, fingerprint, prediction_vector, read, require,
                   source, write)
from .mask_fusion import draw_roc, fuse, locked, save_report

SEALED = DEST / "blind"


def _external_refs(study, df):
    out = df[["id"]].copy()
    if source_mode() and (BLIND / "sealed.json").is_file():
        # 旧盲态预测锁指定了研究锁、病例清单和组学版本。只取三个基线的概率。
        record = read(BLIND / "sealed.json")
        spec = record["source"]
        path = BLIND / "predictions.csv"
        require(spec["lock"] == study.stamp and spec["external"] == digest(DATA / "external/manifest.json")
                and record["predictions"] == digest(path), "原外院预测锁或病例不匹配")
        if (DATA / "external/radiomics.json").is_file():
            require(spec["features"] == digest(DATA / "external/radiomics.json"), "外院组学版本改变")
        saved = pd.read_csv(path, float_precision="round_trip")
        for key, old in BASE.items():
            rows = saved.loc[saved.model == old].set_index("id")
            require(rows.index.is_unique and set(rows.index) == set(df.id), f"原 {old} 外院患者不匹配")
            out[key] = prediction_vector(rows.loc[df.id.tolist(), "probability"], len(df))
        return out, digest(BLIND / "sealed.json")
    from .fusion import inputs
    from .radiomics import read_features
    pack = final_bundle(study.df)
    rad = read_features("external", df, pack["rad_cols"])
    for key, old in BASE.items():
        model = pack["models"][old]
        x = inputs(old, df, rad, {})
        require(x.columns.tolist() == model["columns"], "原基线特征不一致")
        out[key] = prediction_vector(model["model"].predict_proba(x)[:, 1], len(df))
    return out, fingerprint([digest(FIT / "final.joblib"), digest(DATA / "external/radiomics.json")])


def _seal_spec():
    check_independence()
    return dict(home=digest(DATA / "home/manifest.json"), external=digest(DATA / "external/manifest.json"),
                models=NAMES, cutoff=P["cutoff"], threshold=THRESHOLD, mapping=BASE,
                code=code_id("baseline", "mask_fusion", "mask_external"))


def verify():
    current = read(SEALED / "current.json")
    folder = SEALED / current["version"]
    seal = read(folder / "sealed.json")
    require(current["seal"] == digest(folder / "sealed.json") and seal["inputs"] == _seal_spec()
            and folder.name == fingerprint(seal["source"])[:16]
            and seal["predictions"] == digest(folder / "predictions.csv"), "外院预测或来源改变")
    pred = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
    require(list(pred.columns) == ["id", *NAMES] and pred.id.tolist() == cohort("external").id.tolist()
            and pred.id.is_unique, "预测列或外院病例不匹配")
    for key in NAMES:
        prediction_vector(pred[key], len(pred))
    require(np.allclose(fuse(pred)[list(NAMES)], pred[list(NAMES)], rtol=0, atol=1e-12),
            "外院融合关系校验失败")
    return pred, folder, current["seal"]


def predict(study):
    from .controls import predict_masks
    from .study12 import ARM_IDS
    _, lock = locked(study)
    checks = _seal_spec()
    df = cohort("external")
    require("label" not in df and not set(df.id).intersection(study.df.id), "外院清单异常")
    frame, ref = _external_refs(study, df)
    spec = dict(development=lock, baselines=ref, inputs=checks, method="mean_of_5_folds")
    folder = SEALED / fingerprint(spec)[:16]
    seal = folder / "sealed.json"
    if not seal.exists():
        masks = masks_for("external", df)
        by_fold = df[["id"]].copy()
        for arm, name in ARM_IDS.items():
            parts = []
            for k in sorted(ALL):
                head = study.folds[arm, k].load()
                p = prediction_vector(predict_masks(head, masks, np.arange(len(df))), len(df))
                parts.append(p)
                by_fold[f"{name}_fold{k}"] = p
            frame[name] = np.mean(parts, axis=0)
        folder.mkdir(parents=True, exist_ok=True)
        by_fold.to_csv(folder / "fold_predictions.csv", index=False)
        fuse(frame).to_csv(folder / "predictions.csv", index=False)
        write(seal, dict(source=spec, inputs=checks, predictions=digest(folder / "predictions.csv")))
    saved = read(seal)
    require(saved["source"] == spec and saved["predictions"] == digest(folder / "predictions.csv"),
            "外院封存文件与当前研究不一致")
    write(SEALED / "current.json", dict(version=folder.name, seal=digest(seal)))
    return verify()


def _outcomes(pred):
    # 只在显式评分时读取原已评分病例。缺失结局的病例保持原评分范围。
    previous = REPORT / "complete.json"
    if source_mode() and previous.exists() and (BLIND / "sealed.json").exists():
        old = read(previous)
        path = REPORT / "predictions.csv"
        require(old["seal"] == digest(BLIND / "sealed.json")
                and read(BLIND / "sealed.json")["source"]["external"] == digest(DATA / "external/manifest.json")
                and old["files"][path.name] == digest(path), "历史外院评分来源不符")
        target = pd.read_csv(path, usecols=["id", "label"]).drop_duplicates()
        require(target.id.is_unique and len(target) == old["scored"] and set(target.id) <= set(pred.id)
                and old["matched"] == len(pred) and target.label.isin([0, 1]).all(), "原外院结局冲突")
        return target
    key = PRIVATE / "external/key.csv"
    require(digest(key) == read(DATA / "external/manifest.json")["keys"], "外院映射清单有变动")
    mapping = pd.read_csv(key, dtype={"number": str, "id": str})
    require(set(mapping.id) == set(pred.id) and mapping.id.is_unique and mapping.number.is_unique,
            "外院映射与封存名单不符")
    cols = ["影像号", "MOCA"]
    raw = pd.read_excel(source("external", "excel"), sheet_name=CFG["external"]["sheet"],
                        dtype=object, usecols=lambda c: str(c).strip() in cols)
    raw.columns = raw.columns.str.strip()
    require(set(raw) == set(cols), "外院结局表缺列")
    raw["number"] = raw["影像号"].astype("string").str.strip().str.replace(
        r"(?i)^MR\s*", "", regex=True).str.replace(r"\.0+$", "", regex=True)
    z = mapping.merge(raw[raw.number.isin(mapping.number)], on="number", how="left", validate="one_to_one")
    y = pd.to_numeric(z.MOCA, errors="coerce")
    valid = y.between(0, 30).fillna(False)
    return z.loc[valid, ["id"]].assign(label=(y[valid] <= P["cutoff"]).astype(int))


def score(*, unblind=False):
    require(unblind is True, "必须显式开启结局评分")
    pred, _, seal = verify()
    target = _outcomes(pred).sort_values("id").reset_index(drop=True)
    require(set(target.label) == {0, 1}, "有效结局未覆盖两类，无法计算 AUC")
    folder = DEST / "external_report" / seal[:16]
    bind(folder / "source.json", dict(seal=seal, outcomes=fingerprint(target.to_dict("records"))))
    table = pred.merge(target, on="id", validate="one_to_one")
    pred.loc[~pred.id.isin(target.id), ["id"]].to_csv(folder / "missing_outcomes.csv", index=False)
    print("封存", len(pred), "有效", len(table), "未评分", len(pred)-len(table))
    results = save_report(table, folder, filename="predictions")
    draw_roc(table, folder / "roc.png")
    return *results, folder
