"""供算力机运行的合成数据检查。不读取任何医院数据，不加载网络权重。"""
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from psci.core import ALL, C7, NAMES, P
from psci.folds import ARMS, image_scores, rows, scopes, tag
from psci.fusion import fit_scope
from psci.metrics import paired_bootstrap


def run():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(size=(60, 7)), columns=C7)
    df["id"] = [f"H{x:04d}" for x in range(60)]
    df["label"] = np.tile([0, 1], 30)
    df["fold"] = np.repeat(np.arange(1, 6), 12)
    df.loc[::9, "diabetes"] = np.nan
    rad = pd.DataFrame(rng.normal(size=(60, 50)), columns=[f"r{i}" for i in range(50)])
    bank = {}
    for scope in scopes():
        targets = df.iloc[rows(df, ALL - scope)]
        bank[scope] = {i: rng.random(2) for i in targets.id}
    assert len(bank) == 26
    for scope in scopes():
        if len(scope) < 3:
            continue
        for target in (scope, ALL - scope):
            if not target:
                continue
            scores = image_scores(df, bank, scope, target)
            for j, i in enumerate(rows(df, target)):
                source = scope - {int(df.fold[i])}
                assert df.fold[i] not in source and source <= scope
                np.testing.assert_array_equal([scores[k][j] for k in ARMS], bank[source][df.id[i]])
    # 固定折号，翻转全部外层留出标签、破坏见过该折的网络概率。
    # 该折的模型、阈值和预测必须不变。
    clean = df.copy()
    outer = ALL - {1}
    clean.loc[clean.fold == 1, "label"] = 1 - clean.loc[clean.fold == 1, "label"]
    changed_bank = {k: (v if 1 not in k else {}) for k, v in bank.items()}
    with patch.dict(P, {"C": [.01, .1], "percentile": [10], "bootstrap": 25}):
        models_a, a = fit_scope(df, rad, bank, outer)
        models_b, b = fit_scope(clean, rad, changed_bank, outer)
        assert set(models_a) == set(models_b) == set(NAMES)
        first, second = pd.concat(a), pd.concat(b)
        assert len(first) == 12 * 8 and first.fold.eq(1).all()
        pd.testing.assert_frame_equal(first.drop(columns="label"), second.drop(columns="label"))
        for key in NAMES:
            for metric in ("C", "percentile", "threshold"):
                assert models_a[key].get(metric) == models_b[key].get(metric)
        final, no_target = fit_scope(df, rad, bank, ALL)
        assert set(final) == set(NAMES) and not no_target
        y = np.array([1, 0, 1, 0, 1, 0])
        p = np.array([.5, .5, .4, .2, .7, .3])
        samples = paired_bootstrap(y, {"a": p, "b": 1 - p})
        counts = np.random.default_rng(P["seed"]).multinomial(6, np.ones(6)/6, size=25)
        idx = [np.repeat(np.arange(6), n) for n in counts]
        ref = [roc_auc_score(y[i], p[i]) for i in idx if len(set(y[i])) == 2]
        np.testing.assert_allclose(samples["a"], ref)
        np.testing.assert_allclose(samples["a"] + samples["b"], 1)
    print("通过折范围、外折标签隔离、八模型拟合和配对 AUC 检查")


if __name__ == "__main__":
    run()
