"""在算力环境运行 python -m checks.check_study02。不读患者资料，不训练或写入研究目录。"""
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from psci.baseline import BASE, KEYS, NAMES, align
from psci.core import ALL, P
from psci.mask12 import ARMS, make_model
from psci.mask_effects import ABL_NAMES, ABL_PAIRS, INTERVENTIONS, _fold_maps
from psci.mask_explain import grad_cam
from psci.mask_external import score
from psci.mask_fusion import predictions, summarize
from psci.mask_pool import mean_model
from psci.study12 import Fold, Study, _remember, inventory, complete, MEAN


def fails(func):
    try:
        func()
    except ValueError:
        return
    raise AssertionError("错误输入未被拦截")


def sample():
    n = 20
    df = pd.DataFrame(dict(id=[f"H{i:04d}" for i in range(n)],
                           label=[0, 1]*10, fold=np.repeat(range(1, 6), 4)))
    rng = np.random.default_rng(777)
    old = pd.concat([df.assign(model=model, probability=rng.uniform(.1, .9, n), threshold=.53)
                     for model in ("M1", "M2", "M3", "M4")], ignore_index=True).iloc[::-1]
    refs = align(df, old)
    assert np.array_equal(refs.M3, old[old.model == "M4"].sort_values("id").probability)
    wrong = old.copy()
    wrong.loc[wrong.model == "M4", "label"] = 1 - wrong.loc[wrong.model == "M4", "label"]
    fails(lambda: align(df, wrong))
    store = {(arm, k): Fold(arm, k, "new") for arm in (*ARMS, MEAN) for k in ALL}
    masks = (rng.random((n, 4, 3, 64, 64)) > .96).astype(np.uint8)
    st = Study(df, refs, masks, "synthetic", store)
    for k in sorted(ALL):
        _remember(store, "CNN3", k, rng.random(4), "08")
    assert (inventory(st).action == "train").sum() == 15
    for arm in (*ARMS[1:], MEAN):
        for k in sorted(ALL):
            _remember(store, arm, k, rng.random(4), "12")
    fails(lambda: _remember(store, "CNN3", 1, np.zeros(4), "12"))
    return st


def check_protocol():
    assert set(BASE.values()) == {"M1", "M2", "M4"}
    assert len(NAMES) == 9 and len(ABL_PAIRS) == 6 and len(INTERVENTIONS) == 4
    st = sample()
    with patch("psci.study12.verify_lock", return_value=st.stamp), \
         patch("psci.study12._complete") as fit:
        complete(st)
        complete(st, mean_only=True)
        fit.assert_not_called()
        st.folds["LiteRes", 3] = Fold("LiteRes", 3, "new")
        complete(st)
        fit.assert_called_once_with(st, st.folds["LiteRes", 3])
    st = sample()
    table = predictions(st)
    assert table.columns.tolist() == KEYS + list(NAMES)
    for combined, pure in (("M7", "M4"), ("M8", "M5"), ("M9", "M6")):
        assert np.array_equal(table[combined], .5 * (table[pure] + table.M1))
    with patch.dict(P, {"bootstrap": 100}):
        summary, pairs, folds = summarize(table)
        assert len(summary) == 9 and len(folds) == 45 and not pairs.empty
        assert len(summarize(table.drop(columns="fold"))[2]) == 0
        ablated = table[KEYS].assign(**{key: table.M8 for key in ABL_NAMES})
        assert np.allclose(summarize(ablated, ABL_NAMES, ABL_PAIRS)[1].delta_auc, 0)
    with patch("psci.mask_external._outcomes") as outcomes:
        fails(lambda: score(unblind=False))
        outcomes.assert_not_called()


def check_networks():
    torch.manual_seed(41)
    st = sample()
    x = torch.tensor(st.masks[:2], dtype=torch.float32)
    for arm in (*ARMS, MEAN):
        net = (mean_model() if arm == MEAN else make_model(arm)).eval()
        with torch.no_grad():
            assert net.mask(x.flatten(0, 1)).shape == (8, 64)
            assert net(x).shape == (2,)
            assert torch.allclose(net(x), net(x.flip(1)), atol=1e-5)
            if arm == MEAN:
                w = net.attention(torch.zeros(2, 4, 64)).softmax(1)
                assert (w == .25).all()
    from psci.outer import device
    net = make_model("LiteRes").to(device()).eval().requires_grad_(False)
    with patch.object(Fold, "load", return_value=net):
        data = _fold_maps(st, 1, predictions(st))
    assert np.asarray(data["network"]).shape == (8, 4)
    assert np.allclose(np.sum(data["attention"], axis=1), 1)
    native, p = grad_cam(net, st.masks[0], .6)
    assert native.shape == (4, 8, 8) and abs(p - .5*(.6 + data["network"][7][0])) < .001
    print("三种网络、平均池化、八种标注输入及 M8 梯度检查通过")


if __name__ == "__main__":
    check_protocol()
    check_networks()
    print("study02 合成检查通过")
