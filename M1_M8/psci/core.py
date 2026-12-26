"""实验定义、运行目录、数据版本和完整性检查。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
if (ROOT / "local.json").is_file():
    # 各机器可覆盖路径，不允许用本机文件暗改研究协议。
    for site, paths in json.loads((ROOT / "local.json").read_text(encoding="utf-8")).items():
        if site not in ("home", "external") or not set(paths) <= {"patients_root", "excel"}:
            raise ValueError("local.json 仅支持两院的 patients_root 和 excel")
        CFG[site].update(paths)
P = CFG["protocol"]
if not CFG["run"].replace("_", "").replace("-", "").isalnum():
    raise ValueError("run 只能使用字母、数字、下划线和连字符")
OUT = ROOT / "outputs" / CFG["run"]
DATA = OUT / "inputs"
PRIVATE = OUT / "private"
NET = OUT / "networks"
FIT = OUT / "development"
BLIND = OUT / "blind"
REPORT = OUT / "external_report"
ALL = frozenset(range(1, 6))
C5 = ["age", "education", "nihss", "hcy", "ua"]
C7 = C5 + ["fazekas", "diabetes"]
SEQUENCES = ("t1", "t2", "dwi")
NAMES = {"M1": "Clinical5", "M2": "Radiomics", "M3": "ResNet50",
         "M4": "Radiomics_Clinical5", "M5": "ResNet50_Clinical5", "M6": "Clinical7",
         "M7": "ResNet50_Clinical7", "M8": "MeanPool_Clinical5"}
PAIRS = [("M5", "M1"), ("M5", "M4"), ("M3", "M2"), ("M7", "M6"), ("M5", "M8")]
HOME_SHA = "e1322d69788f164269b8f7947f7db8411c8acafb02b842354f1e3646324baf63"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source(site, key):
    return (ROOT / Path(CFG[site][key]).expanduser()).resolve()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def bind(path, spec):
    if path.exists():
        require(read(path) == spec, f"{path.name} 的数据、代码或设置已改变，请另设 run")
    else:
        write(path, spec)


def code_id(*names):
    # macOS / Windows / Linux 的 Git 行尾转换不改变模型来源。
    return {name: fingerprint(Path(__file__).with_name(name + ".py").read_text(encoding="utf-8"))
            for name in names}


def grid():
    return {"size": P["size"], "spacing_mm": P["spacing_mm"], "sequences": list(SEQUENCES),
            "slices": 4, "labels": [1, 2, 3], "orientation": "RAS", "code": code_id("core", "prepare")}


def cohort(site, arrays=False):
    require(site in ("home", "external"), "未知中心")
    base = DATA / site
    manifest = read(base / "manifest.json")
    require(manifest["site"] == site and manifest["grid"] == grid(), "中心或预处理版本不一致")
    require(digest(base / "cases.csv") == manifest["cases"], "清单内容已改变")
    df = pd.read_csv(base / "cases.csv", dtype={"id": str})
    common = ["id", "site", *C7]
    allowed = common + (["label", "fold"] if site == "home" else [])
    require(list(df.columns) == allowed and df.site.eq(site).all(), "清单内容或中心错误")
    require(len(df) == CFG[site]["expected"] and df.id.is_unique and
            df.id.tolist() == manifest["ids"], "患者数、编号或顺序异常")
    if site == "home":
        require(manifest["label_source"] == HOME_SHA and manifest["cutoff"] == P["cutoff"]
                and manifest["seed"] == P["seed"], "本院标签版本或分折设置不匹配")
        require(set(df.fold) == ALL and all(set(g.label) == {0, 1} for _, g in df.groupby("fold")),
                "本院必须有 5 折，每折均含两类")
    if not arrays:
        return df
    data = []
    for key in ("images", "masks"):
        path = base / (key + ".npy")
        require(digest(path) == manifest[key], f"{key} 缓存损坏或来源不符")
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        require(x.shape == (len(df), 4, 3, P["size"], P["size"]), "影像或标注维度不符")
        data.append(x)
    return df, *data


def check_independence():
    a, b = [read(DATA / s / "manifest.json") for s in ("home", "external")]
    require(a["site"] == "home" and b["site"] == "external" and a["grid"] == b["grid"] == grid(),
            "中心或预处理不匹配")
    for key in ("ids", "image_hashes"):
        require(not set(a[key]).intersection(b[key]), "两院存在重复的编号或完全相同的三序列，请核查")


def prediction_vector(values, n):
    a = np.asarray(values, dtype=float)
    require(a.shape == (n,) and np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all(), "概率无效")
    return a
