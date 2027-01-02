"""固定的 Clinical5 概率等权融合、九模型汇总与配对比较。"""
import numpy as np
import pandas as pd

from .baseline import BASE, DEST, KEYS, NAMES, THRESHOLD
from .core import (ALL, P, bind, code_id, digest, fingerprint, prediction_vector,
                   read, require, write)
from .metrics import interval, metrics, paired_bootstrap

LINKS = {"M7": "M4", "M8": "M5", "M9": "M6"}
PAIRS = (("M8", "M1"), ("M8", "M3"), ("M8", "M7"), ("M8", "M9"),
         ("M5", "M4"), ("M5", "M6"), ("M5", "M2"), ("M4", "M2"), ("M6", "M2"),
         ("M7", "M1"), ("M7", "M3"), ("M9", "M1"), ("M9", "M3"))


def combine(clinical, network):
    return .5 * (clinical + network)


def fuse(table):
    out = table.copy()
    for key, base in LINKS.items():
        out[key] = combine(out.M1, out[base])
    for key in NAMES:
        prediction_vector(out[key], len(out))
    require(out.id.is_unique, "患者重复")
    return out


def predictions(study):
    from .study12 import ARM_IDS
    data = study.refs[KEYS + list(BASE)].copy()
    require(data[KEYS].equals(study.df[KEYS]), "患者、标签或折号变化")
    for arm, key in ARM_IDS.items():
        data[key] = study.vector(arm)
    return fuse(data)


def summarize(table, names=NAMES, pairs=PAIRS):
    y = table.label.to_numpy(dtype=int)
    require(table.id.is_unique and set(y) == {0, 1}, "需有两类有效结局，每位患者限一行")
    scores = {k: prediction_vector(table[k], len(table)) for k in names}
    boot = paired_bootstrap(y, scores)
    summary, by_fold, diffs = {}, [], []
    for name, p in scores.items():
        row = dict(model=name, name=names[name], threshold=THRESHOLD, **metrics(y, p, THRESHOLD),
                   **interval(boot[name]))
        if "fold" in table:
            parts = []
            for fold in sorted(ALL):
                idx = table.fold.to_numpy() == fold
                parts.append(dict(model=name, fold=fold, **metrics(y[idx], p[idx], THRESHOLD)))
            row["mean_fold_auc"] = np.mean([v["auc"] for v in parts])
            by_fold.extend(parts)
        summary[name] = row
    for a, b in pairs:
        bad_a, bad_b = (scores[a] >= THRESHOLD) != y, (scores[b] >= THRESHOLD) != y
        change = {"delta_" + k: summary[a][k] - summary[b][k] for k in
                  ("auc", "accuracy", "sensitivity", "specificity", "brier", "fn", "fp")}
        diffs.append(dict(model=a, reference=b, **change, **interval(boot[a] - boot[b]),
                          corrected=int((~bad_a & bad_b).sum()), new_errors=int((bad_a & ~bad_b).sum())))
    return pd.DataFrame(summary.values()), pd.DataFrame(diffs), pd.DataFrame(by_fold)


def save_report(table, folder, names=NAMES, pairs=PAIRS, filename="oof"):
    folder.mkdir(exist_ok=True, parents=True)
    summary, differences, folds = summarize(table, names, pairs)
    for stem, frame in ((filename, table), ("metrics", summary), ("comparisons", differences),
                        ("fold_metrics", folds)):
        if not frame.empty:
            frame.to_csv(folder / f"{stem}.csv", index=False)
    return summary, differences


def draw_roc(table, path):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained")
    for ax, keys, title in zip(axes, [("M2", "M4", "M5", "M6"), ("M1", "M3", "M7", "M8", "M9")],
                               ["A    Imaging models", "B    Clinical and combined models"]):
        ax.plot([0, 1], [0, 1], color="#a4b1b9", ls="--", lw=1)
        for key, color in zip(keys, ["#596d80", "#cd734c", "#6654a5", "#008274", "#987120"]):
            fpr, tpr, _ = roc_curve(table.label, table[key])
            auc = roc_auc_score(table.label, table[key])
            ax.plot(fpr, tpr, label=f"{key}   {NAMES[key]}   {auc:.3f}", color=color,
                    lw=2.4 if key in ("M5", "M8") else 1.5)
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1.01), xlabel="1 – specificity",
               ylabel="Sensitivity", title=title)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    try:
        fig.savefig(path, dpi=220)
    finally:
        plt.close(fig)


def specification(study):
    from .mask12 import ARMS
    return dict(study=study.stamp, mapping=BASE, models=NAMES, threshold=THRESHOLD,
                fusion="equal", weights=study.identity(ARMS), bootstrap=P["bootstrap"],
                code=code_id("baseline", "study12", "mask_fusion", "metrics"))


def develop(study):
    from .study12 import inventory
    table = predictions(study)
    spec = specification(study)
    folder = DEST / "development" / fingerprint(spec)[:16]
    bind(folder / "source.json", spec)
    result = save_report(table, folder)
    draw_roc(table, folder / "roc.png")
    inventory(study).to_csv(folder / "sources.csv", index=False)
    study.refs.to_csv(folder / "original_baselines.csv", index=False)
    lock = dict(spec=spec, oof=digest(folder / "oof.csv"))
    bind(folder / "lock.json", lock)
    write(DEST / "development" / "current.json",
          dict(version=folder.name, lock=digest(folder / "lock.json")))
    return *result, folder


def locked(study):
    table = predictions(study)
    root = DEST / "development"
    current = read(root / "current.json")
    folder = root / current["version"]
    lock = read(folder / "lock.json")
    require(digest(folder / "lock.json") == current["lock"] and lock["spec"] == specification(study)
            and lock["oof"] == digest(folder / "oof.csv"), "研究锁、网络或预测已改变，请先核对 03")
    old = pd.read_csv(folder / "oof.csv", float_precision="round_trip")
    require(table[KEYS].equals(old[KEYS]) and np.array_equal(table[list(NAMES)], old[list(NAMES)]),
            "当前九模型无法还原 03 的逐例预测")
    return table, current["lock"]
