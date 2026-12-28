"""在 02 的算力环境运行。不访问病例或下载权重，使用合成输入检查 06 和 07。"""
from io import BytesIO
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
from torch import nn

from psci.ablation import channels, image_oof, new_head
from psci.core import ALL, C7, P
from psci.explain import draw_case, fusion_terms, grad_cam, select_cases
from psci.folds import check_scope, rows, scopes
from psci.fusion import fit_one
from psci.network import init_heads, set_seed
from psci.outer import device


def check_folds():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(50, 7)), columns=C7)
    df["fold"] = np.repeat(np.arange(1, 6), 10)
    df["id"] = [f"H{i:04d}" for i in range(len(df))]
    df["label"] = np.tile([0, 1], 25)
    df.loc[::7, "age"] = np.nan
    bank = {s: {pid: rng.random(2) for pid in df.id.iloc[rows(df, ALL-s)]} for s in scopes()}
    scope = ALL - {1}
    rec = dict(run="synthetic", folds=sorted(scope), train=df.id.iloc[rows(df, scope)].tolist(),
               target=list(bank[scope]), attention=[.5]*10, mean=[.5]*10)
    check_scope(df, scope, rec, "synthetic")
    rec["train"][0] = rec["target"][0]
    try:
        check_scope(df, scope, rec, "synthetic")
    except ValueError:
        pass
    else:
        raise AssertionError("混入留出患者的权重记录必须被拒绝")

    def records(frame, group, scope):
        target = frame.id.iloc[rows(frame, ALL-scope)].tolist()
        return {"target": target}, [bank[scope][pid][0] for pid in target]

    with patch("psci.ablation.scope_record", records):
        result = image_oof(df, "M3", "inner")
        changed = df.copy()
        changed.loc[changed.fold == 1, "label"] = 1-changed.loc[changed.fold == 1, "label"]
        other = image_oof(changed, "M3", "inner")
        np.testing.assert_allclose(result.threshold[df.fold == 1], other.threshold[df.fold == 1])
        assert image_oof(df, "M3", "fixed").threshold.eq(.5).all()
    table = pd.DataFrame(dict(id=list("abcd"), label=[1, 0, 0, 1], threshold=[.5, .6, .3, .7],
                              probability=[.5, .5, .5, .5], model="M5", fold=1))
    selected = select_cases(table)
    assert selected.category.tolist() == ["TP", "TN", "FP", "FN"]
    assert select_cases(table, ids=["d", "a"]).id.tolist() == ["d", "a"]
    with patch.dict(P, {"C": [.01, .1]}):
        for key in ("M5", "M7", "M8"):
            saved, p = fit_one(key, df, pd.DataFrame(index=df.index), bank, ALL-{1})
            ref = df[df.fold == 1].assign(probability=p, threshold=saved["threshold"])
            terms, _ = fusion_terms(df, key, 1, bank, ref)
            np.testing.assert_allclose(1/(1+np.exp(-terms.sum(axis=1))), p, atol=1e-7)
    return next(selected.itertuples())


def check_heatmap(case):
    set_seed(10)
    dev = device()
    # 用小卷积替代 ImageNet 主干，输出维数、池化与主模型相同。
    body = nn.Module()
    body.body = nn.Sequential(nn.Conv2d(3, 2048, 1, stride=8), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
    body.register_buffer("mean", torch.zeros(1, 3, 1, 1))
    body.register_buffer("std", torch.ones(1, 3, 1, 1))
    body.requires_grad_(False).to(dev).eval()
    x, m = torch.rand(1, 4, 3, 32, 32, device=dev), torch.rand(1, 4, 3, 32, 32, device=dev)
    heads = init_heads(dev).eval()
    for i, group in enumerate(("t1", "t2", "dwi")):
        assert torch.equal(channels(x, group), x[:, :, i:i+1].expand_as(x))
    for group, head in [("M3", heads["attention"]), ("no_attention", heads["mean"]),
                        ("no_mask", new_head("no_mask").eval()), ("t2", heads["attention"])]:
        cam, w, p, q, peak = grad_cam(body, head, x, m, group)
        assert cam.shape == (4, 32, 32) and 0 <= cam.min() <= cam.max() <= 1
        assert np.isclose(w.sum(), 1) and np.isclose(p, q) and peak >= 0
        if group == "no_attention":
            np.testing.assert_allclose(w, .25)
        if group == "no_mask":
            assert not hasattr(head, "mask")
            other = grad_cam(body, head, x, 1-m, group)
            np.testing.assert_allclose(cam, other[0])
        if group == "M3":
            negative = grad_cam(body, head, x, m, group, fusion=(0., -1.))
            assert max(peak, negative[-1]) > 0
            assert np.isclose(negative[3], 1 / (1 + np.exp(p)))
            constant = grad_cam(body, head, x, m, group, fusion=(0., 0.))
            assert constant[-1] == 0 and constant[3] == .5
            buf = BytesIO()
            draw_case(buf, case, x[0].cpu().numpy(), cam, w, group)
            assert buf.getvalue().startswith(b"\x89PNG")
    assert all(p.grad is None for p in heads.parameters())


if __name__ == "__main__":
    check_heatmap(check_folds())
    print("通过合成检查：折内阈值、病例分组、融合贡献、消融输入、梯度与 PNG。")
