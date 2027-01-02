"""06 增补批次。读取 03 锁，按病例复用概率，封存后在数据端独立评分。"""
import numpy as np
import pandas as pd

from . import external_data as data
from .baseline import BASE, DEST, NAMES, THRESHOLD, final_bundle, source_mode
from .core import (ALL, BLIND, C5, CFG, FIT, P, code_id, cohort, digest, fingerprint,
                   prediction_vector, read, require, source, write)
from .mask_fusion import draw_roc, fuse, locked, save_report
from .metrics import metrics

SEALED = DEST / "blind" / "updates"
NETWORKS = ("M4", "M5", "M6")


def _inputs(batch):
    return dict(batch=batch, models=NAMES, mapping=BASE, cutoff=P["cutoff"], threshold=THRESHOLD,
                code=code_id("baseline", "mask_fusion", "external_update", "metrics", "fusion"))


def _previous(study, lock, df, cases):
    """只采用原清单、组学和开发锁能证明来源的结果，绝不按行号拼接。"""
    from . import mask_external as legacy

    if not any(r["original"] for r in cases) or not (data.OLD / "manifest.json").exists():
        return {}, {}
    old = cohort("external")
    meta = read(data.OLD / "manifest.json")
    images = dict(zip(meta["ids"], meta["image_hashes"], strict=True))
    stamp = digest(data.OLD / "manifest.json")
    prior = None
    path = legacy.SEALED / "current.json"
    if path.is_file():
        directory = path.parent / read(path)["version"]
        spec = read(directory / "sealed.json")["source"]
        if spec["development"] == lock and spec["inputs"]["external"] == stamp:
            prior, folder, _ = legacy.verify()
            by_fold = folder / "fold_predictions.csv"
            if by_fold.exists():
                folds = pd.read_csv(by_fold, float_precision="round_trip")
                require(folds.id.equals(prior.id), "原 06 分折预测名单不同")
                for name in NETWORKS:
                    cols = [f"{name}_fold{k}" for k in sorted(ALL)]
                    require(np.allclose(folds[cols].mean(axis=1, skipna=False), prior[name],
                                        rtol=0, atol=1e-12), "原 06 分折均值与封存概率不符")
                prior = prior.merge(folds, on="id", validate="one_to_one")
    if prior is None and source_mode() and (BLIND / "sealed.json").is_file():
        spec = read(BLIND / "sealed.json")["source"]
        if spec["lock"] == study.stamp and spec["external"] == stamp:
            prior, _ = legacy._external_refs(study, old)
    if prior is None:
        return {}, {}
    clinical = old.set_index("id")[C5]
    prior = prior.set_index("id")
    bases, nets = {}, {}
    for i, case in enumerate(cases):
        key = case["id"]
        if images.get(key) != case["image"] or meta["raw"].get(key) != case["raw"]:
            continue
        row = prior.loc[key]
        if np.allclose(clinical.loc[key].to_numpy(dtype=float), df.loc[i, C5].to_numpy(dtype=float),
                       rtol=0, atol=1e-12, equal_nan=True):
            bases[key] = {k: float(row[k]) for k in BASE}
        if "M4" in row:
            nets[key] = {k: float(row[k]) for k in row.index if k in NETWORKS or "_fold" in k}
    return bases, nets


def _baseline(study, df, cases, missing):
    from .fusion import inputs

    require((FIT / "final.joblib").is_file(), "新外院病例需要原 development/final.joblib，请恢复文件，无需训练")
    pack = final_bundle(study.df)
    records = [read(data.check_files(cases[i]) / "features.json") for i in missing]
    rad = pd.DataFrame(records).replace([np.inf, -np.inf], np.nan)
    # 提取器仅保存有限值。单个新增病例可能缺某类 ROI、ROI 过小或部分特征无定义。
    # 在核对提取代码和版本后按本院列补空，由已拟合的本院插补器处理。
    require(all(all(f"roi{n}_pixels" in row for n in (1, 2, 3)) for row in records),
            "增补组学记录不完整")
    for row in records:
        texture = [k for k in row if "_stat_" in k]
        require(not texture or any(k in pack["rad_cols"] for k in texture),
                "影像组学强度特征与本院列不匹配")
    rad = rad.reindex(columns=pack["rad_cols"])
    sub = df.iloc[missing].reset_index(drop=True)
    result = sub[["id"]].copy()
    for name, old in BASE.items():
        model = pack["models"][old]
        x = inputs(old, sub, rad, {})
        require(x.columns.tolist() == model["columns"], "临床或组学输入列与本院模型不一致")
        result[name] = prediction_vector(model["model"].predict_proba(x)[:, 1], len(sub))
    return result.set_index("id").to_dict("index")


def _networks(study, df, cases, missing):
    from .controls import predict_masks
    from .study12 import ARM_IDS

    absent = [f"{a}/{k}" for a in ARM_IDS for k in sorted(ALL) if study.folds[a, k].path is None]
    require(not absent, "请恢复已有五折权重，不会重训：" + ", ".join(absent))
    masks = np.stack([np.load(data.check_files(cases[i]) / "mask.npy", allow_pickle=False)
                      for i in missing])
    require(masks.shape == (len(missing), 4, 3, P["size"], P["size"]) and masks.dtype == np.uint8,
            "增补病例标注形状或类型不符")
    result = df.iloc[missing][["id"]].copy()
    for arm, name in ARM_IDS.items():
        parts = []
        for k in sorted(ALL):
            head = study.folds[arm, k].load()
            p = prediction_vector(predict_masks(head, masks, np.arange(len(missing))), len(missing))
            parts.append(p)
            result[f"{name}_fold{k}"] = p
        result[name] = np.mean(parts, axis=0)
    return result.set_index("id").to_dict("index")


def _reuse(study, df, cases, lock, kind, old, compute):
    """基线依赖临床与组学，标注分支只依赖掩膜。改临床时不再推理网络。"""
    values, paths, missing = {}, {}, []
    for i, case in enumerate(cases):
        key = case["id"]
        inputs = [case["clinical"], case["features"]] if kind == "baseline" else case["mask"]
        token = fingerprint([lock, kind, key, inputs, code_id("external_update", "fusion")])
        path = SEALED / "cache" / kind / f"{token}.json"
        paths[key] = path
        if path.exists():
            record = read(path)
            require(record["checksum"] == fingerprint([token, record["values"]]), "外院逐例概率缓存异常")
            values[key] = record["values"]
        elif key not in old:
            missing.append(i)
    print(kind, "复用", len(df) - len(missing), "本次推理", len(missing))
    fresh = compute(study, df, cases, missing) if missing else {}
    for key, path in paths.items():
        if key not in values:
            row = old[key] if key in old else fresh[key]
            prediction_vector(list(row.values()), len(row))
            write(path, dict(values=row, checksum=fingerprint([path.stem, row])))
            values[key] = row
    return pd.DataFrame([values[key] for key in df.id])


def _load(folder, digest_seal, df, batch):
    seal = read(folder / "sealed.json")
    spec = seal["source"]
    require(digest_seal == digest(folder / "sealed.json") and spec["inputs"] == _inputs(batch)
            and folder.name == fingerprint(spec)[:16] and spec["method"] == "mean_of_5_folds",
            "预测版本与当前 00 批次不匹配，请同步后重新运行 06")
    require(all(digest(folder / f"{stem}.csv") == seal[stem] for stem in ("predictions", "fold_predictions")),
            "封存结果有变动")
    pred = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
    require(list(pred.columns) == ["id", *NAMES] and pred.id.equals(df.id)
            and np.allclose(fuse(pred)[list(NAMES)], pred[list(NAMES)], rtol=0, atol=1e-12),
            "外院名单或融合概率不一致")
    return pred, folder, digest_seal


def _verify_batch(df, batch):
    path = SEALED / f"{batch}.json"
    require(path.is_file(), "当前 00 批次尚未完成预测，请运行 06 预测单元格或同步对应封存目录")
    pointer = read(path)
    return _load(SEALED / pointer["version"], pointer["seal"], df, batch)


def verify():
    df, _, batch = data.current()
    return _verify_batch(df, batch)


def predict(study):
    require(all(fold.p is not None for fold in study.folds.values()),
            "请恢复 03 对应的本院五折预测记录。06 不补训，也不改变研究锁")
    _, lock = locked(study)
    df, manifest, batch = data.current()
    require(read(FIT / "lock.json")["study"]["features"] == manifest["versions"]["home_features"],
            "增补组学与本院研究版本不一致")
    spec = dict(development=lock, inputs=_inputs(batch), method="mean_of_5_folds")
    folder = SEALED / fingerprint(spec)[:16]
    seal = folder / "sealed.json"
    if not seal.exists():
        cases = manifest["cases"]
        for case in cases:
            data.check_files(case)
        bases, nets = _previous(study, lock, df, cases)
        baseline = _reuse(study, df, cases, lock, "baseline", bases, _baseline)
        network = _reuse(study, df, cases, lock, "network", nets, _networks)
        pred = fuse(pd.concat([df[["id"]], baseline[list(BASE)], network[list(NETWORKS)]], axis=1))
        folder.mkdir(parents=True, exist_ok=True)
        pred.to_csv(folder / "predictions.csv", index=False)
        folds = network.filter(like="_fold")
        pd.concat([df[["id"]], folds], axis=1).to_csv(folder / "fold_predictions.csv", index=False)
        write(seal, dict(source=spec, predictions=digest(folder / "predictions.csv"),
                         fold_predictions=digest(folder / "fold_predictions.csv")))
    else:
        print("本批次已封存，直接复用全部预测")
    require(read(seal)["source"] == spec, "预测目录与 03 研究锁不匹配")
    stamp = digest(seal)
    pointer = SEALED / f"{batch}.json"
    if pointer.is_file():
        previous = read(pointer)
        require(previous["version"] != folder.name or previous["seal"] == stamp,
                "本批次已封存的预测记录发生改变")
    result = _load(folder, stamp, df, batch)
    write(pointer, dict(version=folder.name, seal=stamp))
    return result


def _outcomes(df, manifest):
    path = data.LOCAL / (manifest["keys"] + ".csv")
    require(path.is_file() and digest(path) == manifest["keys"], "请在保留 00 私有映射的数据端评分")
    mapping = pd.read_csv(path, dtype=str)
    require(mapping.id.equals(df.id) and mapping.number.is_unique, "编号映射与外院封存名单不同")
    cols = ["影像号", "MOCA"]
    raw = pd.read_excel(source("external", "excel"), sheet_name=CFG["external"]["sheet"],
                        dtype=object, usecols=lambda c: str(c).strip() in cols)
    raw.columns = raw.columns.str.strip()
    require(set(raw.columns) == set(cols), "外院结局表缺列")
    raw["number"] = raw["影像号"].astype("string").str.strip().str.replace(
        r"(?i)^MR\s*", "", regex=True).str.replace(r"\.0+$", "", regex=True)
    joined = mapping.merge(raw[raw.number.isin(mapping.number)], on="number", how="left",
                           validate="one_to_one", indicator=True)
    require(joined["_merge"].eq("both").all(), "工作簿病例已变化，请重跑 00")
    y = pd.to_numeric(joined.MOCA, errors="coerce")
    valid = y.between(0, 30).fillna(False)
    return joined.loc[valid, ["id"]].assign(label=(y[valid] <= P["cutoff"]).astype(int))


def score(*, unblind=False, expected=None):
    require(unblind is True, "必须单独开启结局评分")
    df, manifest, batch = data.current()
    pred, _, seal = _verify_batch(df, batch)
    require(seal == expected, "预测已切换，请先重新确认本批次封存结果")
    target = _outcomes(df, manifest)
    table = pred.merge(target, on="id", validate="one_to_one")
    print("封存", len(pred), "有效", len(table), "未评分", len(pred) - len(table))
    require(set(target.label) == {0, 1}, "有效结局未覆盖两类，无法计算总体 AUC")
    spec = dict(seal=seal, outcomes=fingerprint(target.to_dict("records")), bootstrap=P["bootstrap"])
    folder = DEST / "external_report" / "updates" / fingerprint(spec)[:16]
    complete = folder / "complete.json"
    if complete.exists():
        record = read(complete)
        require(record["source"] == spec and all(digest(folder / name) == sha
                for name, sha in record["files"].items()), "评分报告校验失败")
        print("复用已校验的本批次报告")
        return pd.read_csv(folder / "metrics.csv"), pd.read_csv(folder / "comparisons.csv"), folder
    folder.mkdir(parents=True, exist_ok=True)
    pred.loc[~pred.id.isin(target.id), ["id"]].to_csv(folder / "missing_outcomes.csv", index=False)
    original = {r["id"] for r in manifest["cases"] if r["original"]}
    groups = []
    subsets = [("original", pred.id.isin(original)), ("added", ~pred.id.isin(original))]
    if any(r["original"] is None for r in manifest["cases"]):
        subsets = [("unknown", pred.id.notna())]
    for name, subset in subsets:
        part = table[table.id.isin(pred.loc[subset, "id"])]
        for key in NAMES:
            stats = metrics(part.label, part[key], THRESHOLD) if len(part) else {"n": 0}
            groups.append(dict(group=name, model=key, matched=int(subset.sum()), **stats))
    pd.DataFrame(groups).to_csv(folder / "subgroups.csv", index=False)
    results = save_report(table, folder, filename="predictions")
    draw_roc(table, folder / "roc.png")
    outputs = {p.name: digest(p) for p in folder.iterdir() if p.suffix in {".csv", ".png"}}
    write(complete, dict(source=spec, files=outputs))
    return *results, folder
