"""study02 的标注研究。config.run 指向输入，所有新结果固定写到 study02。"""
import numpy as np
import pandas as pd

from .core import (ALL, C5, DATA, FIT, OUT, P, ROOT, bind, cohort, digest,
                   prediction_vector, read, require, write)
from .folds import rows

DEST = ROOT / "outputs" / "study02"
KEYS = ["id", "fold", "label"]
BASE = {"M1": "M1", "M2": "M2", "M3": "M4"}  # 新编号 -> 旧预测列
NAMES = dict(M1="Clinical5", M2="Radiomics", M3="Radiomics + Clinical5",
             M4="CNN3", M5="LiteRes", M6="ResNet18",
             M7="CNN3 + Clinical5", M8="LiteRes + Clinical5", M9="ResNet18 + Clinical5")
THRESHOLD = .5


def source_mode():
    require(OUT.name in ("study01", "study02"), "run 必须为 study01（复用）或 study02（独立建库）")
    return OUT.name == "study01"


def masks_for(site, df):
    base = DATA / site
    meta = read(base / "manifest.json")
    path = base / "masks.npy"
    require(df.id.tolist() == meta["ids"] and digest(path) == meta["masks"], "标注或患者顺序有变动")
    m = np.load(path, mmap_mode="r", allow_pickle=False)
    require(m.shape == (len(df), 4, 3, P["size"], P["size"]) and m.dtype == np.uint8,
            "标注缓存维度或数据类型异常")
    return m


def check_inputs(site):
    if not (DATA / site / "manifest.json").is_file():
        require(not source_mode(), f"请接入原 study01/inputs/{site}，不会改写历史数据")
        from .prepare import prepare
        prepare(site)
    df = cohort(site)
    masks_for(site, df)
    print(site, "已校验人工标注与清单", len(df), "人")
    return df


def _fit_new(df):
    # 只供从零建库时使用。三个旧模板均无需神经网络概率。
    import joblib
    from .fusion import fit_one
    from .radiomics import extract_site, read_features
    require(not source_mode(), "禁止重拟合 study01 基线")
    if not (DATA / "home/radiomics.json").is_file():
        extract_site("home")
    rad = read_features("home", df)
    spec = dict(home=digest(DATA / "home/manifest.json"), protocol=P,
                features=digest(DATA / "home/radiomics.json"), mapping=BASE)
    bind(FIT / "baseline_plan.json", spec)
    parts, final = [], {}
    for k in [*sorted(ALL), 0]:
        for key in BASE.values():
            model, prob = fit_one(key, df, rad, {}, ALL - {k})
            if k:
                part = df.iloc[rows(df, {k})][KEYS].copy()
                parts.append(part.assign(model=key, probability=prob, threshold=model["threshold"]))
            else:
                final[key] = model
    pd.concat(parts).to_csv(FIT / "oof.csv", index=False)
    joblib.dump(dict(models=final, rad_cols=rad.columns.tolist(), train_ids=df.id.tolist()),
                FIT / "final.joblib")
    write(FIT / "lock.json", dict(study=spec, files={name: digest(FIT / name)
                                                   for name in ("oof.csv", "final.joblib")}))


def verify_lock():
    lock = read(FIT / "lock.json")
    study = lock["study"]
    require(study["home"] == digest(DATA / "home/manifest.json") and study["protocol"] == P,
            "基线锁与本院版本、分折协议不符")
    require(lock["files"]["oof.csv"] == digest(FIT / "oof.csv"), "原基线折外预测校验失败")
    if source_mode():
        require(all(study["models"][k] == v for k, v in
                    {"M1": "Clinical5", "M2": "Radiomics", "M4": "Radiomics_Clinical5"}.items()),
                "study01 基线编号变化")
    else:
        require(study["mapping"] == BASE, "基线编号变化")
    return digest(FIT / "lock.json")


def align(df, data):
    result = df[KEYS].copy()
    for new, old in BASE.items():
        part = data.loc[data.model == old].set_index("id")
        require(part.index.is_unique and set(part.index) == set(df.id), f"{old} 基线病例不全或重复")
        aligned = part.loc[df.id.tolist()].reset_index()
        require(aligned[KEYS].equals(df[KEYS]), f"{old} 基线标签或折号不符")
        result[new] = prediction_vector(aligned.probability, len(df))
        result[new + "_original_threshold"] = prediction_vector(aligned.threshold, len(df))
    return result


def references(build=False):
    df = cohort("home")
    if not (FIT / "lock.json").is_file():
        require(build and not source_mode(), "缺少 development/lock.json，请核对原结果或先运行 01")
        _fit_new(df)
    stamp = verify_lock()
    data = pd.read_csv(FIT / "oof.csv", float_precision="round_trip")
    refs = align(df, data)
    if build:
        folder = DEST / "baselines" / stamp[:16]
        bind(folder / "source.json", dict(lock=stamp, mapping=BASE))
        refs.to_csv(folder / "oof.csv", index=False)
    return df, refs, stamp


def final_bundle(df):
    import joblib
    verify_lock()
    path = FIT / "final.joblib"
    require(digest(path) == read(FIT / "lock.json")["files"][path.name], "临床及组学模型版本不符")
    pack = joblib.load(path)
    require(pack["train_ids"] == df.id.tolist() and pack["models"]["M1"]["columns"] == C5,
            "最终模型训练名单或 Clinical5 变量不符")
    return pack
