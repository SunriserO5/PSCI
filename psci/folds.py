"""按训练折集合索引概率。只依赖 numpy，临床拟合可在 CPU 上重复。"""
from itertools import combinations
import numpy as np

from .core import ALL, DATA, NET, P, code_id, digest, fingerprint, prediction_vector, read, require

ARMS = ("attention", "mean")


def scopes():
    for n in (4, 3, 2, 5):
        for group in combinations(sorted(ALL), n):
            yield frozenset(group)


def tag(scope):
    return "".join(str(k) for k in sorted(scope))


def rows(df, scope):
    return np.flatnonzero(df.fold.isin(scope).to_numpy())


def plan(df):
    # 临床协变量不进入网络训练。只依赖编号、折号、标签和影像缓存。
    meta = read(DATA / "home" / "manifest.json")
    return {"cohort": fingerprint(df[["id", "fold", "label"]].to_dict("records")),
            "images": meta["images"], "masks": meta["masks"], "grid": meta["grid"],
            "params": {k: P[k] for k in ("seed", "epochs", "batch_size", "lr")},
            "code": code_id("network", "folds")}


def check_scope(df, scope, record, run_id):
    tr, te = rows(df, scope), rows(df, ALL - scope)
    require(record["run"] == run_id and record["folds"] == sorted(scope), "网络训练来源不符")
    require(record["train"] == df.id.iloc[tr].tolist() and record["target"] == df.id.iloc[te].tolist()
            and not set(record["train"]).intersection(record["target"]), "网络训练或预测患者串折")
    for arm in ARMS:
        prediction_vector(record[arm], len(te))
    if scope == ALL:
        require(record["weights"] == digest(NET / "final.pt"), "全本院模型与训练记录不符")


def load_bank(df):
    spec = read(NET / "plan.json")
    require(spec["plan"] == plan(df), "训练设置、数据或网络代码发生变化")
    bank = {}
    for scope in scopes():
        rec = read(NET / f"train_{tag(scope)}.json")
        check_scope(df, scope, rec, fingerprint(spec))
        bank[scope] = dict(zip(rec["target"], zip(rec["attention"], rec["mean"])))
    return bank


def image_scores(df, bank, scope, target):
    """训练行用 scope 去掉自身折。留出行用全部 scope，绝不使用留出折。"""
    require(bool(scope) and bool(target) and (scope | target) <= ALL and
            (target == scope or scope.isdisjoint(target)), "训练与目标折关系错误")
    out = []
    for row in df.iloc[rows(df, target)].itertuples():
        origin = scope - {row.fold}
        require(row.fold not in origin and origin <= scope, "影像评分串折")
        out.append(bank[origin][row.id])
    values = np.asarray(out)
    return {arm: prediction_vector(values[:, j], len(out)) for j, arm in enumerate(ARMS)}
