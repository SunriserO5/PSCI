"""统一报告八个模型的患者级结果。内部使用各外折专属阈值，外院使用锁定阈值。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from .core import NAMES, PAIRS, P, prediction_vector, require


def youden(y, p):
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    valid = np.isfinite(thresholds) & (thresholds >= 0) & (thresholds <= 1)
    return float(thresholds[valid][np.argmax((tpr - fpr)[valid])])


def metrics(y, p, t):
    y = np.asarray(y, dtype=int)
    p = prediction_vector(p, len(y))
    t = np.asarray(t, dtype=float)
    require(np.isin(y, [0, 1]).all() and np.all((t >= 0) & (t <= 1)), "标签或阈值无效")
    pos, pred = y == 1, p >= t
    fn, fp = int(np.sum(pos & ~pred)), int(np.sum(~pos & pred))
    return dict(n=len(y), positives=int(pos.sum()), fn=fn, fp=fp,
                auc=roc_auc_score(y, p) if len(set(y)) == 2 else np.nan,
                accuracy=np.mean(pred == pos),
                sensitivity=np.mean(pred[pos]) if pos.any() else np.nan,
                specificity=np.mean(~pred[~pos]) if (~pos).any() else np.nan,
                brier=np.mean((p - y)**2))


def paired_bootstrap(y, prob):
    # 同一组重采样患者用于所有模型。用每位患者的抽样次数计算带并列的 AUC。
    rng = np.random.default_rng(P["seed"])
    counts = rng.multinomial(len(y), np.ones(len(y)) / len(y), size=P["bootstrap"])
    positive, negative = counts[:, y == 1], counts[:, y == 0]
    denom = positive.sum(axis=1) * negative.sum(axis=1)
    ok = denom > 0
    samples = {}
    for key, scores in prob.items():
        delta = scores[y == 1, None] - scores[None, y == 0]
        concordant = (delta > 0).astype(float) + 0.5 * (delta == 0)
        samples[key] = ((positive[ok] @ concordant) * negative[ok]).sum(axis=1) / denom[ok]
    return samples


def interval(samples):
    if not len(samples):
        return {"ci_lower": np.nan, "ci_upper": np.nan, "valid_bootstrap": 0}
    lo, hi = np.quantile(samples, [.025, .975])
    return {"ci_lower": lo, "ci_upper": hi, "valid_bootstrap": len(samples)}


def summarize(long, folder, external=False):
    require(set(long.model) == set(NAMES) and not long.duplicated(["model", "id"]).any(),
            "模型缺失或同一患者被重复评分")
    groups = {key: long[long.model == key].sort_values("id").reset_index(drop=True) for key in NAMES}
    ref = groups["M1"]
    require(len(ref) > 0 and all(g[["id", "label"]].equals(ref[["id", "label"]]) for g in groups.values()),
            "模型间的患者或标签不一致")
    y = ref.label.to_numpy(dtype=int)
    prob = {key: g.probability.to_numpy(dtype=float) for key, g in groups.items()}
    boot = paired_bootstrap(y, prob) if external else {}
    summary, folds, pairs, errors = {}, [], [], {}
    for key, g in groups.items():
        row = {"model": key, "name": NAMES[key], **metrics(y, prob[key], g.threshold)}
        errors[key] = (prob[key] >= g.threshold.to_numpy()) != y
        if external:
            require(g.threshold.nunique() == 1, "同一模型的外部阈值不唯一")
            row.update(threshold=g.threshold.iloc[0], **interval(boot[key]))
        else:
            for k, val in g.groupby("fold"):
                folds.append(dict(model=key, fold=k, threshold=val.threshold.iloc[0],
                                  **metrics(val.label, val.probability, val.threshold)))
            row["mean_fold_auc"] = np.mean([r["auc"] for r in folds if r["model"] == key])
        summary[key] = row
    for model, ref_key in PAIRS:
        delta = {f"delta_{k}": summary[model][k] - summary[ref_key][k]
                 for k in ("auc", "accuracy", "brier", "fn", "fp", "sensitivity", "specificity")}
        pairs.append(dict(model=model, reference=ref_key, **delta,
                          corrected=int((errors[ref_key] & ~errors[model]).sum()),
                          new_errors=int((~errors[ref_key] & errors[model]).sum()),
                          **(interval(boot[model] - boot[ref_key]) if external else {})))
    result, diff = pd.DataFrame(summary.values()), pd.DataFrame(pairs)
    folder.mkdir(exist_ok=True, parents=True)
    if folds:
        pd.DataFrame(folds).to_csv(folder / "fold_metrics.csv", index=False)
    result.to_csv(folder / "metrics.csv", index=False)
    diff.to_csv(folder / "comparisons.csv", index=False)
    return result, diff
