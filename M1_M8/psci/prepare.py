"""两院的准入、四层配准影像和临床输入。外院从字段白名单建表。"""
from io import BytesIO
import hashlib
import re
import subprocess

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import affine_transform
from sklearn.model_selection import StratifiedKFold

from .core import (C7, CFG, DATA, HOME_SHA, P, PRIVATE, ROOT, bind, check_independence,
                   cohort, digest, grid, require, source, write)

FILES = ("t1_flair.nii.gz", "t2.nii.gz", "dwi_b1000.nii.gz", "Untitled.nii.gz")
FIELDS = dict(number="影像号", age="年龄", education="受教育年限", nihss="NIHSS",
              hcy="同型半胱氨酸μmol/L", ua="尿酸μmol/L", fazekas="Fazekas", diabetes="糖尿病")


def number(value):
    match = re.fullmatch(r"(?:MR\s*)?(\d+)(?:\.0+)?", str(value).strip(), re.I)
    require(match is not None, "无法解析影像号，请核对表格")
    return match.group(1)


def home_excel():
    path = source("home", "excel")
    if path.is_file() and digest(path) == HOME_SHA:
        return path
    try:
        raw = subprocess.check_output(["git", "-C", str(ROOT.parent), "show", "b9b4816:moca.xlsx"],
                                      stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("未找到本院更正版，请将 home.excel 指向 git b9b4816:moca.xlsx 的副本") from exc
    require(hashlib.sha256(raw).hexdigest() == HOME_SHA, "Git 更正版指纹不一致")
    print("配置路径未提供指定更正版，已从本地 Git b9b4816 只读加载。")
    return BytesIO(raw)


def read_table(site):
    home = site == "home"
    fields = dict(FIELDS, layer="脑室体素最大层" if home else "侧脑室层")
    if home:
        fields["moca"] = "MOCA"
    names = {value: key for key, value in fields.items()}
    path = home_excel() if home else source(site, "excel")
    table = pd.read_excel(path, sheet_name=CFG[site]["sheet"], dtype=object,
                          usecols=lambda col: str(col).strip() in names)
    table.columns = [names[str(x).strip()] for x in table.columns]
    require(set(table) == set(fields) and table.columns.is_unique, f"{site} 必需列不完整")
    table["sheet_row"] = table.index + 2
    table = table.dropna(subset=list(fields), how="all").copy()
    table["number"] = table.number.map(number)
    require(table.number.is_unique, f"{site} 影像号重复，请按患者核实索引检查")
    return table


def directories(site):
    root = source(site, "patients_root")
    require(root.is_dir(), f"请配置 {site}.patients_root，须直接包含病例目录")
    pattern = r"MR\s*(\d+)$" if site == "home" else r"(?:^|\s)(\d{7})$"
    found = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        m = re.search(pattern, folder.name.strip(), re.I)
        if not m:
            require(not (folder / "配准图像").is_dir(), "发现编号无法识别的配准病例目录")
            continue
        key = m.group(1)
        require(key not in found, f"{site} 的目录编号重复")
        found[key] = folder / "配准图像"
    return found


def inventory(site):
    require(site in ("home", "external"), "未知中心")
    folders = directories(site)
    df = read_table(site)
    # 先取交集，缺少表格记录、病例目录或配准子目录的病例不参与分折和缓存。
    numbers = set(df.number)
    extra = sorted(folders.keys() - numbers)
    folders = {key: path for key, path in folders.items() if key in numbers and path.is_dir()}
    matched = df.number.isin(folders)
    private = PRIVATE / site
    private.mkdir(parents=True, exist_ok=True)
    audit = df[["sheet_row", "number"]].copy()
    audit["status"] = np.where(matched, "matched", "missing_folder")
    if extra:
        audit = pd.concat([audit, pd.DataFrame({"number": extra, "status": "missing_table"})])
    audit.to_csv(private / "inventory.csv", index=False)
    print(f"{'本院' if site == 'home' else '外院'}　缺表格记录 {len(extra)} 例，"
          f"缺文件夹 {(~matched).sum()} 例，纳入 {len(folders)} 例")
    df = df.loc[matched].sort_values("number").reset_index(drop=True)
    require(not df.empty, f"{site} 没有可用的配对病例，请核对表格与目录路径")
    df["site"] = site
    prefix = "H" if site == "home" else "E"
    df["id"] = [f"{prefix}{i:04d}" for i in range(1, len(df) + 1)]
    diabetes = df.diabetes.astype("string").str.strip().replace("", pd.NA)
    df["diabetes"] = diabetes.map({"有": 1, "是": 1, "1": 1, "1.0": 1,
                                   "无": 0, "否": 0, "0": 0, "0.0": 0})
    require(not (diabetes.notna() & df.diabetes.isna()).any(), "糖尿病编码异常")
    for key in C7 + ["layer"]:
        df[key] = pd.to_numeric(df[key], errors="raise").astype(float)
        require(not np.isinf(df[key]).any(), f"{key} 有无穷值")
    require(df.fazekas.dropna().isin([0, 1, 2, 3]).all(), "Fazekas 编码异常")
    require((df.layer.ge(1) & df.layer.mod(1).eq(0)).all(), "四层起点必须为正整数")
    df["layer"] = df.layer.astype(int)
    if site == "home":
        scores = pd.to_numeric(df.moca, errors="raise")
        require(scores.notna().all() and scores.between(0, 30).all(), "本院结局无效，请核实")
        df["label"] = (scores <= P["cutoff"]).astype(int)
        require(set(df.label) == {0, 1} and df.label.value_counts().min() >= 5, "无法分层五折")
        df["fold"] = 0
        for k, (_, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=P["seed"])
                                      .split(df, df.label), 1):
            df.loc[val, "fold"] = k
    return df, folders


def aligned_case(folder, first):
    volumes = [nib.load(str(folder / file)) for file in FILES]
    ref = volumes[0]
    require(len(ref.shape) == 3 and first >= 1 and first + 3 <= ref.shape[2], "四层超出原图")
    require(all(v.shape == ref.shape and np.allclose(v.affine, ref.affine, rtol=0,
                 atol=[1e-4, 1e-4, 1e-4, 1e-3]) for v in volumes), "病例内图像与标注空间不一致")
    orient = nib.orientations.io_orientation(ref.affine)
    require(np.isfinite(orient).all() and orient[2, 0] == 2, "原始第三轴必须为头脚方向")
    zoom = nib.affines.voxel_sizes(ref.affine)
    order = np.argsort(orient[:, 0])
    xy = zoom[order[:2]]
    require(np.isfinite(xy).all() and np.all(xy > 0), "像素间距无效")
    window = slice(first - 1, first + 3)
    labels = np.asarray(volumes[-1].dataobj)
    require(np.isin(labels, [0, 1, 2, 3]).all(), "人工标注存在未知类别")
    outside = int(np.count_nonzero(labels) - np.count_nonzero(labels[:, :, window]))
    size = P["size"]
    scale = P["spacing_mm"] / xy
    matrix = np.diag([*scale, 1.0])

    def warp(a, is_mask=False):
        # 先在原始第三轴取层，再同时重排轴、翻转。只改变平面网格，不在层间插值。
        a = nib.orientations.apply_orientation(a, orient)
        origin = (np.asarray(a.shape[:2]) - 1 - scale * (size - 1)) / 2
        if is_mask:
            coords = np.argwhere(a > 0)
            pos = (coords[:, :2] - origin) / scale
            require(((pos >= -0.5) & (pos < size - 0.5)).all(), "统一视野会裁掉标注，请检查网格")
        return affine_transform(a, matrix, offset=[*origin, 0.0], output_shape=(size, size, 4),
                                order=0 if is_mask else 1, mode="constant", cval=0, prefilter=False)

    selected = labels[:, :, window].astype(np.uint8)
    mask = warp(selected, True)
    require(np.any(mask), "选定四层没有标注，请确认是空病灶还是漏标")
    require(set(np.unique(selected)) == set(np.unique(mask)), "重采样改变标注类别集合，请复核")
    raw, norm = [], []
    image_hash = hashlib.sha256()
    for v in volumes[:3]:
        a = np.asarray(v.dataobj, dtype=np.float32)
        require(np.isfinite(a).all(), "影像有非有限值")
        image_hash.update(np.ascontiguousarray(a))
        block = a[:, :, window]
        lo, hi = np.percentile(block, [1.0, 99.5])
        require(hi > lo, "四层信号范围异常")
        raw.append(warp(block))
        norm.append(warp(np.clip((block - lo) / (hi - lo), 0, 1).astype(np.float32)))
    qc = dict(first=first, original_shape="x".join(map(str, ref.shape)),
              orientation="".join(nib.aff2axcodes(ref.affine)), spacing_x=float(xy[0]),
              spacing_y=float(xy[1]), outside_voxels=outside,
              before_voxels=int(np.count_nonzero(selected)), after_voxels=int(np.count_nonzero(mask)),
              area_before_mm2=float(np.count_nonzero(selected) * np.prod(xy)),
              area_after_mm2=float(np.count_nonzero(mask) * P["spacing_mm"] ** 2),
              fov_exceeds_grid=bool(np.any(np.asarray(ref.shape)[order[:2]] * xy > size * P["spacing_mm"] + 0.01)),
              marked_slices=int(np.any(mask, axis=(0, 1)).sum()),
              **{f"label_{i}": int(np.sum(mask == i)) for i in (1, 2, 3)})
    images = np.stack(norm).transpose(3, 0, 1, 2)
    masks = np.stack([mask == i for i in (1, 2, 3)]).transpose(3, 0, 1, 2)
    return images, masks, np.stack(raw), mask, qc, image_hash.hexdigest()


def prepare(site):
    df, folders = inventory(site)
    private, base = PRIVATE / site, DATA / site
    base.mkdir(exist_ok=True, parents=True)
    ids = df.id.tolist()
    clean = df[["id", "site", *C7] + (["label", "fold"] if site == "home" else [])]
    keys = df[["id", "number", "sheet_row", "layer"]]
    key_csv = keys.to_csv(index=False)
    cases_csv = clean.to_csv(index=False)
    spec = dict(site=site, grid=grid(), ids=ids,
                keys=hashlib.sha256(key_csv.encode()).hexdigest(),
                cases=hashlib.sha256(cases_csv.encode()).hexdigest())
    if site == "home":
        spec.update(seed=P["seed"], cutoff=P["cutoff"], label_source=HOME_SHA)
    bind(base / "plan.json", spec)
    if (base / "manifest.json").exists():
        print("复用已完成缓存。如原影像或标注发生改变，请更换 run。")
        cohort(site, arrays=True)
        return pd.read_csv(private / "qc.csv")
    (private / "key.csv").write_bytes(key_csv.encode())
    (base / "cases.csv").write_bytes(cases_csv.encode())
    shape = (len(df), 4, 3, P["size"], P["size"])
    x = np.lib.format.open_memmap(base / "images.npy", mode="w+", dtype="float16", shape=shape)
    m = np.lib.format.open_memmap(base / "masks.npy", mode="w+", dtype="uint8", shape=shape)
    raw_dir = private / "raw"
    raw_dir.mkdir(exist_ok=True)
    checks, hashes = [], []
    for i, row in df.iterrows():
        try:
            x[i], m[i], raw, mask, info, sig = aligned_case(folders[row.number], row.layer)
        except Exception as exc:
            raise ValueError(f"{row.id} 原表第 {row.sheet_row} 行未通过影像检查") from exc
        require(sig not in hashes, "同中心出现相同影像，请核对重复检查")
        hashes.append(sig)
        np.savez(raw_dir / f"{row.id}.npz", images=raw, labels=mask)
        checks.append(dict(id=row.id, sheet_row=row.sheet_row, **info))
    x.flush()
    m.flush()
    del x, m
    qc = pd.DataFrame(checks)
    qc.to_csv(private / "qc.csv", index=False)
    write(base / "manifest.json", dict(spec, image_hashes=hashes,
          images=digest(base / "images.npy"), masks=digest(base / "masks.npy"),
          raw={i: digest(raw_dir / f"{i}.npz") for i in ids}))
    return qc


def prepare_both():
    require(source("home", "patients_root") != source("external", "patients_root"), "两院目录不能相同")
    reports = [prepare(site) for site in ("home", "external")]
    check_independence()
    return pd.concat(reports, ignore_index=True)


def preview(case_id):
    """只在保存原始数据的机器显示叠图，默认不写文件。"""
    import matplotlib.pyplot as plt
    site = "home" if case_id.startswith("H") else "external"
    require(case_id in set(cohort(site).id), "未找到此研究编号")
    with np.load(PRIVATE / site / "raw" / f"{case_id}.npz", allow_pickle=False) as sample:
        images, mask = sample["images"], sample["labels"]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), constrained_layout=True)
    for channel, name in enumerate(["T1-FLAIR", "T2", "DWI"]):
        lo, hi = np.percentile(images[channel], [1, 99.5])
        for s, ax in enumerate(axes[channel]):
            ax.imshow(images[channel, :, :, s].T, origin="lower", cmap="gray", vmin=lo, vmax=hi)
            for code, color in enumerate(["tomato", "lime", "cyan"], 1):
                roi = mask[:, :, s].T == code
                if roi.any():
                    ax.contour(roi, levels=[0.5], colors=[color], linewidths=0.65)
            ax.set_title(f"{name} · {s+1}")
            ax.set_axis_off()
    fig.suptitle(case_id)
    plt.show()
    plt.close(fig)
