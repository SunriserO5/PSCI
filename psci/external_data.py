"""00 外院增补。独立保存去标识输入和数据端映射，旧版清单只读。"""
import hashlib
from importlib.metadata import version
from io import BytesIO

import numpy as np
import pandas as pd

from .baseline import DEST
from .core import (C5, DATA, FIT, PRIVATE, code_id, cohort, digest, fingerprint,
                   grid, read, require, source, write)

INPUTS = DEST / "external_inputs"
LOCAL = DEST / "private" / "external_updates"
OLD = DATA / "external"


def _matched():
    from .prepare import directories, read_table

    require(source("home", "patients_root") != source("external", "patients_root"),
            "两院病例目录不能相同")
    folders = directories("external")
    df = read_table("external")  # 原白名单，不含 MOCA
    extra = sorted(folders.keys() - set(df.number))
    paired = df.number.isin([key for key, path in folders.items() if path.is_dir()])
    audit = df[["number", "sheet_row"]].copy()
    audit["status"] = np.where(paired, "matched", "missing_folder")
    if extra:
        audit = pd.concat([audit, pd.DataFrame(dict(number=extra, status="missing_table"))])
    LOCAL.mkdir(parents=True, exist_ok=True)
    audit.to_csv(LOCAL / "inventory.csv", index=False)
    print(f"外院　缺表格记录 {len(extra)} 例，缺文件夹 {(~paired).sum()} 例，纳入 {paired.sum()} 例")
    df = df.loc[paired, ["number", "sheet_row", "layer", *C5]].sort_values("number").copy()
    require(len(df), "没有配对的外院病例，请核对目录和工作簿")
    for col in ["layer", *C5]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
        require(not np.isinf(df[col]).any(), f"{col} 含无穷值")
    require((df.layer.ge(1) & df.layer.mod(1).eq(0)).all(), "外院侧脑室层必须为正整数")
    return df, folders


def _versions():
    """将特征环境与锁定的本院特征描述绑定，算力端无需安装 MIRP。"""
    path = DATA / "home/radiomics.json"
    require(path.is_file(), "请在数据端接入原 inputs/home/radiomics.json，无需重提本院组学")
    spec = read(path)
    require(spec["manifest"] == digest(DATA / "home/manifest.json")
            and spec["code"] == code_id("radiomics"), "本院组学来源与预处理不符")
    return dict(home_features=digest(path), mirp=spec["mirp"], skimage=spec["skimage"])


def _history():
    """保留原 E 编号。无映射时先按三序列匹配，复用结果还需核验四层数据。"""
    registry = LOCAL / "ids.json"
    ids = {}
    if registry.exists():
        saved = read(registry)
        ids = saved["ids"]
        require(fingerprint(ids) == saved["checksum"], "外院编号登记文件已改变")
    old, features = {}, None
    if (OLD / "manifest.json").is_file():
        df = cohort("external")
        meta = read(OLD / "manifest.json")
        old = dict(zip(meta["image_hashes"], meta["ids"], strict=True))
        require(len(old) == len(df), "旧外院存在相同三序列")
        key = PRIVATE / "external/key.csv"
        if key.is_file():
            require(digest(key) == meta["keys"], "旧外院编号映射校验失败")
            mapping = pd.read_csv(key, dtype=str)
            require(mapping.id.tolist() == meta["ids"] and mapping.number.is_unique, "旧外院映射不唯一")
            for row in mapping.itertuples():
                require(ids.setdefault(row.number, row.id) == row.id, "历史编号冲突，请核对映射")
        if (OLD / "radiomics.json").is_file() and (OLD / "radiomics.csv").is_file():
            from .radiomics import read_features
            features = read_features("external", df).set_axis(df.id.tolist())
    else:
        print("没有旧外院清单，无法核验首批身份。本次按新输入准备，不复用未经核验的历史结果。")
    require(len(ids) == len(set(ids.values())), "不同影像号共用了同一外院编号")
    return ids, old, features


def _case(folder, layer, versions, old, features):
    from .prepare import FILES, aligned_case
    from .radiomics import extract_case

    require(all((folder / file).is_file() for file in FILES), "配准图像缺少三序列或人工标注")
    files = [digest(folder / file) for file in FILES]
    token = fingerprint([files, layer, grid(), versions, code_id("external_data", "radiomics")])
    base = INPUTS / "cases" / token
    path = base / "case.json"
    if path.is_file():
        record = read(path)
        require(record["case"]["token"] == token and fingerprint(record["case"]) == record["checksum"],
                "外院病例缓存来源不符")
        check_files(record["case"])
        return record["case"], "缓存"

    _, mask, raw, labels, qc, image = aligned_case(folder, layer)
    # 原版 manifest.raw 是 np.savez(images=..., labels=...) 的 SHA256，包含四层标注。
    with BytesIO() as buf:
        np.savez(buf, images=raw, labels=labels)
        raw_hash = hashlib.sha256(buf.getbuffer()).hexdigest()
    prior = old.get(image)
    if prior:
        original = read(OLD / "manifest.json")["raw"][prior]
        # 不同 numpy 版本可能产生不同的 ZIP 头。能核验旧文件时再逐元素核对。
        path_old = PRIVATE / "external/raw" / f"{prior}.npz"
        if raw_hash != original and path_old.is_file() and digest(path_old) == original:
            with np.load(path_old, allow_pickle=False) as saved:
                if np.array_equal(raw, saved["images"]) and np.array_equal(labels, saved["labels"]):
                    raw_hash = original
    if prior and features is not None and raw_hash == original:
        row = features.loc[prior].dropna().to_dict()
        notes, action = [], "原组学"
    else:
        require(version("mirp") == versions["mirp"] and version("scikit-image") == versions["skimage"],
                f"请使用本院组学环境 mirp=={versions['mirp']}、scikit-image=={versions['skimage']}")
        row, notes = extract_case("external", raw, labels)
        row.pop("id")
        action = "提取"
    require(files == [digest(folder / file) for file in FILES], "读取期间文件发生变化，请重跑 00")
    base.mkdir(parents=True, exist_ok=True)
    np.save(base / "mask.npy", mask, allow_pickle=False)
    write(base / "features.json", row)
    write(LOCAL / "qc" / f"{token}.json", dict(qc=qc, notes=notes))
    case = dict(token=token, image=image, raw=raw_hash, mask=digest(base / "mask.npy"),
                features=digest(base / "features.json"))
    write(path, dict(case=case, checksum=fingerprint(case)))
    return case, action


def check_files(case):
    base = INPUTS / "cases" / case["token"]
    for name, key in (("mask.npy", "mask"), ("features.json", "features")):
        require(digest(base / name) == case[key], f"外院 {name} 缓存校验失败")
    return base


def _validate(spec):
    home = read(DATA / "home/manifest.json")
    cases = spec["cases"]
    ids = [r["id"] for r in cases]
    images = [r["image"] for r in cases]
    require(spec["home"] == digest(DATA / "home/manifest.json") and home["site"] == "home"
            and spec["grid"] == home["grid"] == grid()
            and spec["code"] == code_id("external_data", "radiomics"), "本院来源或预处理版本不符")
    require(len(set(ids)) == len(set(images)) == len(cases) > 0
            and not set(ids).intersection(home["ids"]) and not set(images).intersection(home["image_hashes"]),
            "院内或跨院出现重复编号或完全相同的三序列，请核查")
    require(all(set(r) == {"id", "original", "clinical", "token", "image", "raw", "mask", "features"}
                and set(r["clinical"]) == set(C5) for r in cases), "外院缓存列异常")
    if (FIT / "lock.json").exists():
        require(read(FIT / "lock.json")["study"]["features"] == spec["versions"]["home_features"],
                "本院组学版本与基线锁不符")
    return pd.DataFrame([dict(id=r["id"], **r["clinical"]) for r in cases]).astype(
        {col: float for col in C5})


def current():
    path = INPUTS / "current.json"
    require(path.is_file(), "未找到新版外院清单。请先在数据端运行 00 并同步 external_inputs")
    pointer = read(path)
    require("version" in pointer, "00 尚未完成，不能使用旧批次代替本次新增病例")
    spec = read(INPUTS / "versions" / (pointer["version"] + ".json"))
    require(fingerprint(spec) == pointer["version"], "外院批次清单发生改变")
    return _validate(spec), spec, pointer["version"]


def refresh():
    """仅在数据端执行。失败时保留各版文件，但不让 06 静默读取上次结果。"""
    write(INPUTS / "current.json", dict(status="scanning"))
    df, folders = _matched()
    versions = _versions()
    ids, old, features = _history()
    used = set(ids.values())
    cases, counts = [], {"缓存": 0, "原组学": 0, "提取": 0}
    counter = 1
    for i, row in enumerate(df.itertuples(), 1):
        try:
            case, action = _case(folders[row.number], int(row.layer), versions, old, features)
        except Exception as exc:
            raise ValueError(f"外院工作簿第 {row.sheet_row} 行预处理失败，请核对原文件及组学环境") from exc
        prior = old.get(case["image"])
        if row.number not in ids:
            if prior:
                require(prior not in used, "已有三序列对应其他影像号，请核实重复患者")
                ids[row.number] = prior
            else:
                while f"X{counter:04d}" in used:
                    counter += 1
                ids[row.number] = f"X{counter:04d}"
            used.add(ids[row.number])
        key = ids[row.number]
        require(not prior or prior == key, "影像与原病例编号不一致，请检查目录是否互换")
        clinical = {k: None if pd.isna(getattr(row, k)) else float(getattr(row, k)) for k in C5}
        cases.append(dict(case, id=key, original=key in old.values() if old else None, clinical=clinical))
        counts[action] += 1
        print(f"外院 {i}/{len(df)}　{key}　{action}", flush=True)
    cases.sort(key=lambda r: r["id"])
    mapping = pd.DataFrame(dict(number=df.number, id=df.number.map(ids))).sort_values("id")
    data = mapping[["id", "number"]].to_csv(index=False, lineterminator="\n").encode()
    keys = hashlib.sha256(data).hexdigest()
    spec = dict(home=digest(DATA / "home/manifest.json"), versions=versions, grid=grid(),
                code=code_id("external_data", "radiomics"), cases=cases, keys=keys)
    frame = _validate(spec)
    stamp = fingerprint(spec)
    (LOCAL / f"{keys}.csv").write_bytes(data)
    write(LOCAL / "ids.json", dict(ids=ids, checksum=fingerprint(ids)))
    write(INPUTS / "versions" / f"{stamp}.json", spec)
    write(INPUTS / "current.json", dict(version=stamp))
    if old:
        original = sum(c["original"] for c in cases)
        print("原队列匹配", original, "本次未配对的原病例", len(old) - original, "累计补入", len(frame) - original)
    print("组学处理", counts)
    print("外院批次", stamp[:16], "预测输入", INPUTS)
    return frame
