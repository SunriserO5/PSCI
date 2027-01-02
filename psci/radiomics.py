"""复用旧 01 的 MIRP 逐层特征定义。输入为统一物理网格上的原始强度。"""
from importlib.metadata import version
import numpy as np
import pandas as pd

from .core import (DATA, PRIVATE, SEQUENCES, bind, code_id, cohort, digest, read, require, write)


def shape_features_2d(mask):
    from skimage.measure import regionprops

    region = regionprops(mask.astype(np.uint8))[0]
    return {
        "area_pixels": float(region.area),
        "perimeter_pixels": float(region.perimeter_crofton),
        "major_axis_pixels": float(region.axis_major_length),
        "minor_axis_pixels": float(region.axis_minor_length),
        "equivalent_diameter_pixels": float(region.equivalent_diameter_area),
        "eccentricity": float(region.eccentricity),
        "solidity": float(region.solidity),
        "extent": float(region.extent),
    }


def extract_case(patient_id, images, labels):
    settings = {"normalize": True, "normalizeScale": 100, "binWidth": 25}
    from mirp import extract_features

    # MIRP的这个分箱选项沿用原来的固定宽度规则，不需要安装PyRadiomics。
    options = {
        "by_slice": True,
        "ibsi_compliant": False,
        "image_modality": "MR",
        "base_feature_families": ["statistics", "intensity_histogram", "glcm", "glrlm", "glszm", "ngldm", "ngtdm"],
        "base_discretisation_method": "fixed_bin_size_pyradiomics",
        "base_discretisation_bin_width": float(settings["binWidth"]),
        "intensity_normalisation": "standardisation" if settings["normalize"] else "none",
        "intensity_scaling": float(settings["normalizeScale"]) if settings["normalize"] else 1.0,
        "tissue_mask_type": "none",
        "bias_field_correction": False,
        "new_spacing": None,
        "anti_aliasing": False,
        "glcm_spatial_method": "2d_average",
        "glrlm_spatial_method": "2d_average",
        "glszm_spatial_method": "2d",
        "ngldm_spatial_method": "2d",
        "ngtdm_spatial_method": "2d",
        "write_features": False,
        "export_features": True,
        "parallel_backend": "none",
    }
    # 只取特征列，避免把MIRP返回的文件名、患者信息等元数据当作模型输入。
    prefixes = ("stat_", "ih_", "cm_", "rlm_", "szm_", "ngl_", "ngt_")
    notes = []
    row, values = {"id": patient_id}, {}
    for label in (1, 2, 3):
        row[f"roi{label}_pixels"] = int((labels == label).sum())
        row[f"roi{label}_slice_fraction"] = float(np.mean([(labels[:, :, s] == label).any() for s in range(4)]))
        for s in range(4):
            # nibabel数组为X,Y,Z；MIRP接收Z,Y,X，单层需保留长度为1的Z轴。
            mask = labels[:, :, s].T == label
            coordinates = np.argwhere(mask)
            if not len(coordinates):
                continue
            if len(coordinates) < 2 or np.any(np.ptp(coordinates, axis=0) < 1):
                notes.append({"id": patient_id, "slice": s + 1, "label": label,
                              "reason": "ROI不足二维范围，形状和纹理留空"})
                continue
            # 同一标注的形状只计算一次，不在三个序列中重复。
            for name, value in shape_features_2d(mask).items():
                if np.isfinite(value):
                    values.setdefault(f"roi{label}_shape2d_{name}", []).append(value)
            for channel, sequence in enumerate(SEQUENCES):
                try:
                    tables = extract_features(
                        image=np.ascontiguousarray(images[channel][:, :, s].T[None], dtype=np.float64),
                        mask=np.ascontiguousarray(mask[None], dtype=np.uint8),
                        roi_name="1", **options)
                    if not tables or tables[0] is None or len(tables[0]) != 1:
                        raise ValueError("MIRP未返回这一层ROI的单行特征。")
                    features = tables[0].iloc[0]
                    selected = [name for name in features.index if str(name).startswith(prefixes)]
                    if not selected:
                        raise ValueError("MIRP返回结果中没有找到强度或纹理特征。")
                    for name in selected:
                        value = float(features[name])
                        if np.isfinite(value):
                            values.setdefault(f"{sequence}_roi{label}_{name}", []).append(value)
                except (RuntimeError, ValueError, TypeError) as exc:
                    notes.append({"id": patient_id, "slice": s + 1, "label": label,
                                  "reason": f"{sequence}: {exc}"})
                    raise ValueError(f"{patient_id}第{s + 1}层、标签{label}、{sequence}提取失败：{exc}") from exc
    for name, feature in values.items():
        row[name + "_mean"], row[name + "_std"], row[name + "_max"] = np.mean(feature), np.std(feature), np.max(feature)
    return row, notes


def extract_site(site):
    df = cohort(site)
    base = DATA / site
    manifest = read(base / "manifest.json")
    cache = PRIVATE / site / "mirp"
    spec = {"manifest": digest(base / "manifest.json"), "code": code_id("radiomics"),
            "mirp": version("mirp"), "skimage": version("scikit-image")}
    bind(cache / "plan.json", spec)
    records, notes = [], []
    for i, key in enumerate(df.id, 1):
        path = cache / f"{key}.json"
        if not path.exists():
            raw = PRIVATE / site / "raw" / f"{key}.npz"
            require(digest(raw) == manifest["raw"][key], "四层配准缓存有变动")
            with np.load(raw, allow_pickle=False) as data:
                row, warnings = extract_case(key, data["images"], data["labels"])
            write(path, {"row": row, "notes": warnings})
        saved = read(path)
        require(saved["row"]["id"] == key, "影像组学缓存编号不符")
        records.append(saved["row"])
        notes.extend(saved["notes"])
        print(site, i, "/", len(df), key, flush=True)
    table = pd.DataFrame(records)
    table.to_csv(base / "radiomics.csv", index=False)
    pd.DataFrame(notes, columns=["id", "slice", "label", "reason"]).to_csv(cache / "notes.csv", index=False)
    bind(base / "radiomics.json", dict(spec, features=digest(base / "radiomics.csv")))
    return dict(site=site, cases=len(table), features=len(table.columns)-1, notes=len(notes))


def read_features(site, df, columns=None):
    base = DATA / site
    spec = read(base / "radiomics.json")
    require(spec["code"] == code_id("radiomics") and spec["manifest"] == digest(base / "manifest.json")
            and spec["features"] == digest(base / "radiomics.csv"), "影像组学版本不匹配")
    if site == "external":
        home = read(DATA / "home" / "radiomics.json")
        require(all(spec[k] == home[k] for k in ("mirp", "skimage")), "两院 MIRP 或 scikit-image 版本不同")
    x = pd.read_csv(base / "radiomics.csv").set_index("id", verify_integrity=True)
    require(set(x.index) == set(df.id), "影像组学患者集合不一致")
    x = x.loc[df.id].reset_index(drop=True).replace([np.inf, -np.inf], np.nan)
    require(any("_stat_" in c for c in x), "影像组学未提取任何强度特征")
    if columns is not None:
        # 整个外院均未出现的标注类可以无特征列，其他缺列应停止核对。
        for name in set(columns) - set(x):
            allowed = any(f"roi{label}_" in name and (x[f"roi{label}_pixels"] == 0).all()
                          for label in (1, 2, 3))
            require(allowed, f"外院缺少已经锁定的影像组学特征 {name}")
        x = x.reindex(columns=columns)
    return x
