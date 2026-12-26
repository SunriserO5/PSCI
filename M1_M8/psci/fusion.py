"""本院开发。只读本院缓存和已完成的影像概率，不加载神经网络。"""
import itertools
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .core import (ALL, C5, C7, DATA, FIT, NET, NAMES, P, bind, code_id, cohort, digest,
                   read, require, write)
from .folds import image_scores, load_bank, rows
from .metrics import summarize, youden
from .radiomics import read_features

# M3 取注意力分支的原始概率。M2/M4 保留 01 的特征级融合。
DESIGN = {"M1": (C5, None), "M2": ([], "rad"), "M4": (C5, "rad"),
          "M5": (C5, "attention"), "M6": (C7, None), "M7": (C7, "attention"), "M8": (C5, "mean")}


def inputs(key, clinical, rad, scores):
    cols, branch = DESIGN[key]
    x = clinical[cols].reset_index(drop=True).copy()
    if branch == "rad":
        return pd.concat([rad.reset_index(drop=True), x], axis=1)
    if branch:
        x.insert(0, "image_probability", scores[branch])
    return x


def processor(key, rad_cols, percentile):
    num = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    cols, branch = DESIGN[key]
    if branch != "rad":
        return num
    rad = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                        VarianceThreshold(), StandardScaler(), SelectPercentile(f_classif, percentile=percentile))
    transforms = [("rad", rad, rad_cols)]
    if cols:
        transforms.append(("clinical", num, cols))
    return ColumnTransformer(transforms)


def logistic(c):
    return LogisticRegression(C=c, solver="liblinear", max_iter=3000, random_state=P["seed"])


def fit_one(key, df, rad, bank, scope):
    # 对每个内层验证折，连融合训练所用的影像列也必须重新取自更小的训练范围。
    use_network = DESIGN[key][1] in ("attention", "mean")
    def matrix(train, target):
        idx = rows(df, target)
        scores = image_scores(df, bank, train, target) if use_network else {}
        return inputs(key, df.iloc[idx], rad.iloc[idx], scores)

    y = df.label.to_numpy(dtype=int)
    idx = rows(df, scope)
    levels = P["percentile"] if DESIGN[key][1] == "rad" else [None]
    grid = list(itertools.product(levels, P["C"]))
    oof = {g: np.full(len(df), np.nan) for g in grid}
    aucs = {g: [] for g in grid}
    for k in sorted(scope):
        train = scope - {k}
        tr, val = rows(df, train), rows(df, {k})
        a, b = matrix(train, train), matrix(train, {k})
        for pct in levels:
            proc = processor(key, rad.columns.tolist(), pct)
            xt = proc.fit_transform(a, y[tr])
            xv = proc.transform(b)
            for c in P["C"]:
                p = logistic(c).fit(xt, y[tr]).predict_proba(xv)[:, 1]
                oof[pct, c][val] = p
                aucs[pct, c].append(roc_auc_score(y[val], p))
    best = max(grid, key=lambda g: np.mean(aucs[g]))
    inner = oof[best][idx]
    require(np.isfinite(inner).all(), f"{key} 内层概率不完整")
    pct, c = best
    X = matrix(scope, scope)
    model = make_pipeline(processor(key, rad.columns.tolist(), pct), logistic(c)).fit(X, y[idx])
    saved = {"model": model, "columns": X.columns.tolist(), "C": c,
             "percentile": pct, "threshold": youden(y[idx], inner)}
    target = ALL - scope
    p = model.predict_proba(matrix(scope, target))[:, 1] if target else None
    return saved, p


def fit_scope(df, rad, bank, scope):
    train = rows(df, scope)
    test = rows(df, ALL - scope)
    local = {origin: data for origin, data in bank.items() if origin <= scope}
    image_oof = image_scores(df, local, scope, scope)["attention"]
    models = {"M3": {"threshold": youden(df.label.iloc[train], image_oof)}}
    predictions = {}
    if len(test):
        predictions["M3"] = image_scores(df, local, scope, ALL - scope)["attention"]
    for key in DESIGN:
        models[key], predictions[key] = fit_one(key, df, rad, local, scope)
    parts = []
    if len(test):
        for key in NAMES:
            part = df.iloc[test][["id", "fold", "label"]].copy()
            part["model"] = key
            part["probability"] = predictions[key]
            part["threshold"] = models[key]["threshold"]
            parts.append(part)
    return models, parts


def study_spec():
    return {"protocol": P, "models": NAMES, "sklearn": sklearn.__version__,
            "code": code_id("core", "folds", "network", "fusion", "radiomics", "metrics", "blind", "score"),
            "home": digest(DATA / "home" / "manifest.json"),
            "features": digest(DATA / "home" / "radiomics.json"),
            "network": digest(NET / "final.pt"), "network_plan": digest(NET / "plan.json"),
            "fold_files": {f.name: digest(f) for f in sorted(NET.glob("train_*.json"))}}


def fit_study():
    df = cohort("home")
    bank = load_bank(df)
    rad = read_features("home", df)
    spec = study_spec()
    bind(FIT / "plan.json", spec)
    lock = FIT / "lock.json"
    if lock.exists():
        check_lock()
        print("已锁定，读取已有内部报告。")
        return pd.read_csv(FIT / "metrics.csv"), pd.read_csv(FIT / "comparisons.csv")
    oof, settings = [], []
    for k in [*sorted(ALL), 0]:
        scope = ALL - {k}
        print("外层留出折" if k else "全部本院拟合", k if k else len(df), flush=True)
        models, parts = fit_scope(df, rad, bank, scope)
        oof.extend(parts)
        for key, entry in models.items():
            settings.append({"model": key, "heldout_fold": k, "C": entry.get("C"),
                             "percentile": entry.get("percentile"), "threshold": entry["threshold"]})
    frame = pd.concat(oof, ignore_index=True)
    require(len(frame) == len(NAMES) * len(df) and set(frame.id) == set(df.id), "内部预测不完整")
    result = summarize(frame, FIT)
    frame.to_csv(FIT / "oof.csv", index=False)
    pd.DataFrame(settings).to_csv(FIT / "settings.csv", index=False)
    joblib.dump({"models": models, "rad_cols": rad.columns.tolist(), "train_ids": df.id.tolist()},
                FIT / "final.joblib")
    write(lock, {"study": spec, "files": {p.name: digest(p) for p in FIT.iterdir()
           if p.is_file() and p.suffix in {".joblib", ".csv"}}})
    return result


def check_lock():
    lock = read(FIT / "lock.json")
    require(lock["study"] == study_spec(), "锁定后模型、协议、环境或代码变更")
    for name, stamp in lock["files"].items():
        require(digest(FIT / name) == stamp, f"已锁定文件有变动 {name}")
    return lock
