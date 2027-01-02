"""本院 08 对照分析。锁定的原始报告只读，所有新文件在 supplement08 下。"""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from .ablation import ABL
from .controls import ROOT08, control_scores, ensure_controls, inventory
from .core import (ALL, FIT, P, bind, code_id, cohort, digest, fingerprint,
                   prediction_vector, read, require, write)
from .folds import image_scores, load_bank, rows, scopes
from .fusion import check_lock, fit_one, inputs, logistic, processor
from .metrics import metrics
from .outer import OUTER, baseline, fold_meta

KEYS = ["id", "fold", "label"]


def prepare(nested=False):
    check_lock()
    df, x, m = cohort("home", arrays=True)
    require(df.id.str.fullmatch(r"H[0-9]+").all(), "仅允许本院研究编号")
    for k in sorted(ALL):
        info = fold_meta(df, k, baseline(df, k))
        require(digest(OUTER / f"fold_{k}.pt") == info["sha"] and info["max_error"]["attention"] <= 1e-5,
                f"第 {k} 折 M3 权重缺失或不适用于旧预测")
    require(digest(OUTER / "body.pt") == read(OUTER / "body.json")["sha"], "冻结主干校验失败")
    long = pd.read_csv(FIT / "oof.csv", float_precision="round_trip")
    table = df[KEYS].copy()
    for model in ["M1", "M3", "M5"]:
        group = long.loc[long.model == model].set_index("id", drop=False)
        require(group.index.is_unique and set(group.index) == set(df.id), f"{model} 预测病例异常")
        g = group.loc[df.id.tolist()].reset_index(drop=True)
        require(g[KEYS].equals(table[KEYS]), f"{model} 标签、折号或顺序错误")
        table[model] = prediction_vector(g.probability, len(df))
        table[model + "_threshold"] = prediction_vector(g.threshold, len(df))
    for k in sorted(ALL):
        require(np.allclose(table.loc[df.fold == k, "M3"], baseline(df, k)["attention"],
                            atol=1e-7, rtol=0), "02 和 03 影像概率不一致")
    tasks = pd.DataFrame([{"group": g, "scope": "".join(map(str, sorted(s))), "source": src}
                          for g, s, src in inventory(df, nested)])
    # 06 可只拷贝 no_mask 目录。有完整汇总时再核对一次已有逐例概率。
    reference = ABL / "reports" / "fixed" / "t1_t2_dwi_no_mask" / "oof.csv"
    if reference.exists():
        previous = pd.read_csv(reference, float_precision="round_trip")
        old = previous.loc[previous.model == "no_mask"].reset_index(drop=True)
        bank = control_scores(df, "no_mask")
        reuse = [bank[ALL-{r.fold}][r.id] for r in df.itertuples()]
        require(old[KEYS].equals(df[KEYS]) and np.allclose(old.probability, reuse, atol=1e-7, rtol=0),
                "06 的 no_mask 报告与训练记录不符")
    print("本院人数", len(df), "需新增的网络组合", int(tasks.source.eq("missing").sum()))
    return df, x, m, table, tasks


def mask_areas(m):
    # 一次只读一例，保留原始单位，三种标注的并集按四层面积求和。
    pixels = np.array([np.count_nonzero(v.any(axis=1)) for v in m])
    require((pixels > 0).all(), "存在四层标注均为空的病例")
    return pixels * P["spacing_mm"]**2


def stacked(df, feature):
    """沿用 03 的单影像列 + C5 模板。每个范围只提供该范围之外的患者。"""
    bank = {}
    for scope, values in feature.items():
        target = df.id.iloc[rows(df, ALL-scope)].tolist()
        require(set(values) == set(target), "融合特征包含训练患者或缺少留出患者")
        # 03 的 image_scores 同时读取两列，M5 只用第一列，第二列为占位值。
        bank[scope] = {pid: (values[pid], 0.) for pid in target}
    out = np.full(len(df), np.nan)
    settings = []
    for fold in sorted(ALL):
        train = ALL - {fold}
        local = {s: rec for s, rec in bank.items() if s <= train}
        saved, values = fit_one("M5", df, pd.DataFrame(index=df.index), local, train)
        out[rows(df, {fold})] = values
        settings.append(dict(fold=fold, C=saved["C"], threshold=saved["threshold"]))
    return prediction_vector(out, len(df)), settings


def area_bank(df, area):
    # 总面积等比例转换成像素占比以复用 03 的 [0,1] 接口。标准化在每个训练范围内拟合。
    fraction = area / (4 * P["size"]**2 * P["spacing_mm"]**2)
    return {s: {df.id.iloc[i]: float(fraction[i]) for i in rows(df, ALL-s)}
            for s in scopes() if len(s) < 5}


def cached_stack(df, model, feature):
    # 用所有内、外层特征的摘要绑定缓存。只缓存概率和设置，不加载 pickle。
    key = fingerprint({"study": digest(FIT / "lock.json"), "model": model,
                       "code": code_id("study08"), "feature": {str(sorted(s)): v for s, v in feature.items()}})
    path = ROOT08 / "fusion" / f"{model}_{key[:16]}.json"
    if not path.exists():
        p, settings = stacked(df, feature)
        data = dict(key=key, ids=df.id.tolist(), probability=p.tolist(), settings=settings)
        write(path, dict(data, checksum=fingerprint(data)))
    record = read(path)
    stamp = record.pop("checksum")
    require(stamp == fingerprint(record) and record["key"] == key and record["ids"] == df.id.tolist(),
            "融合缓存不匹配")
    return prediction_vector(record["probability"], len(df)), record["settings"]


def report(df, probabilities, area, folder):
    # 统一按 0.5 比较，原 03 的 Youden 阈值另存，不混用。面积仅用于排序。
    y = df.label.to_numpy()
    matrix = df[KEYS].copy()
    all_rows, folds = [], []
    for model, p in {**probabilities, "area_mm2": area}.items():
        matrix[model] = p
        by_fold = []
        for k in [*sorted(ALL), 0]:
            idx = rows(df, {k} if k else ALL)
            result = (dict(n=len(idx), positives=y[idx].sum(), auc=roc_auc_score(y[idx], p[idx]))
                      if model == "area_mm2" else dict(threshold=.5, **metrics(y[idx], p[idx], .5)))
            if k:
                folds.append(dict(model=model, fold=k, **result))
                by_fold.append(result["auc"])
            else:
                all_rows.append(dict(model=model, mean_fold_auc=np.mean(by_fold), **result))
    summary = pd.DataFrame(all_rows).set_index("model")
    pairs = [("M3", "area_mm2"), ("M3", "mask_only"), ("M3", "no_mask"),
             ("mask_only", "area_mm2"), ("area_C5", "M1"), ("M5", "M1"), ("M5", "area_C5"),
             ("MRI_C5_mean", "M1"), ("full_C5_mean", "MRI_C5_mean"),
             ("full_C5_mean", "mask_C5_mean"), ("MRI_C5_nested", "M1"), ("M5", "MRI_C5_nested")]
    diffs = []
    for a, b in pairs:
        if a not in summary.index or b not in summary.index:
            continue
        delta = summary.loc[a] - summary.loc[b]
        diffs.append(dict(model=a, reference=b, **{"delta_" + k: delta[k] for k in
                          ("auc", "accuracy", "sensitivity", "specificity", "brier", "fn", "fp")}))
    summary = summary.reset_index()
    diffs = pd.DataFrame(diffs)
    for name, tbl in (("metrics", summary), ("fold_metrics", pd.DataFrame(folds)),
                      ("comparisons", diffs), ("oof", matrix)):
        tbl.to_csv(folder / f"{name}.csv", index=False)
    return summary, diffs


def run_controls(df, x, m, table, nested=False):
    require(df[KEYS].equals(table[KEYS]), "08 本院病例顺序不一致")
    ensure_controls(df, x, m, nested)
    area = mask_areas(m)
    p = {key: table[key].to_numpy() for key in ("M1", "M3", "M5")}
    controls = {"mask_only": control_scores(df, "mask_only"),
                "no_mask": control_scores(df, "no_mask", nested)}
    for group, bank in controls.items():
        p[group] = prediction_vector([bank[ALL-{r.fold}][r.id] for r in df.itertuples()], len(df))
    # 同一病例的两项均由未见过这一折的模型产生，无学习权重、选择阈值或全表拟合。
    for key, base in (("MRI", "no_mask"), ("full", "M3"), ("mask", "mask_only")):
        p[key + "_C5_mean"] = .5 * (p[base] + p["M1"])
    settings = []
    sources = {"area_C5": area_bank(df, area)}
    if nested:
        sources["MRI_C5_nested"] = controls["no_mask"]
    for model, source in sources.items():
        p[model], choice = cached_stack(df, model, source)
        settings.extend(dict(model=model, **row) for row in choice)
    spec = {"study": digest(FIT / "lock.json"), "nested": nested, "code": code_id("controls", "study08"),
            "scores": fingerprint({k: v.tolist() for k, v in p.items()})}
    folder = ROOT08 / "reports" / ("nested" if nested else "mean") / fingerprint(spec)[:12]
    bind(folder / "source.json", spec)
    pd.DataFrame(settings).to_csv(folder / "fusion_settings.csv", index=False)
    table.to_csv(folder / "original_oof.csv", index=False)
    result, delta = report(df, p, area, folder)
    return result, delta, folder


def fusion_lines(df, table):
    """03 仅保存全本院融合器。以各折已锁定 C 恢复外折直线，不重新搜索 C 或阈值。"""
    spec = {"study": digest(FIT / "lock.json"), "code": code_id("study08")}
    path = ROOT08 / "fusion" / ("m5_lines_" + fingerprint(spec)[:16] + ".json")
    if not path.exists():
        settings = pd.read_csv(FIT / "settings.csv", float_precision="round_trip")
        bank, lines = load_bank(df), {}
        for k in sorted(ALL):
            train = ALL - {k}
            saved = settings[(settings.model == "M5") & (settings.heldout_fold == k)]
            require(len(saved) == 1, "03 缺少 M5 外折设置")
            c = float(saved.C.iloc[0])
            local = {s: v for s, v in bank.items() if s <= train}

            def design(target):
                idx = rows(df, target)
                scores = image_scores(df, local, train, target)
                return inputs("M5", df.iloc[idx], pd.DataFrame(), scores)

            proc = processor("M5", [], None)
            a = proc.fit_transform(design(train))
            lr = logistic(c).fit(a, df.label.iloc[rows(df, train)].to_numpy())
            val = design({k})
            require(val.columns[0] == "image_probability", "M5 影像列不符")
            slope = float(lr.coef_[0, 0] / proc.steps[-1][1].scale_[0])
            offsets = lr.decision_function(proc.transform(val)) - slope * val.image_probability.to_numpy()
            for pid, bias in zip(df.id.iloc[rows(df, {k})], offsets):
                lines[pid] = [float(bias), slope]
        payload = dict(spec=spec, lines=lines)
        verify_lines(table, lines)
        write(path, dict(payload, checksum=fingerprint(payload)))
    payload = read(path)
    stamp = payload.pop("checksum")
    require(stamp == fingerprint(payload) and payload["spec"] == spec, "M5 解释缓存错误")
    verify_lines(table, payload["lines"])
    return payload["lines"]


def verify_lines(table, lines):
    require(set(lines) == set(table.id), "M5 解释遗漏患者")
    recovered = [expit(lines[r.id][0] + lines[r.id][1] * r.M3) for r in table.itertuples()]
    require(np.allclose(recovered, table.M5, atol=1e-7, rtol=0), "不能复现 03 的全部折外概率")
