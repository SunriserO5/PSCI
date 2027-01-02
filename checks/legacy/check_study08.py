"""算力端独立运行的 08 合成检查。只用合成数组和内存缓冲，不读取任何研究数据。"""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import expit

from psci.audit_maps import analyze, head_envelope, shapley3, spatial
from psci.controls import MaskOnly, ensure_controls, inventory
from psci.core import ALL, C7, P
from psci.folds import rows, scopes
from psci.network import init_heads, set_seed
from psci.outer import device
from psci.study08 import area_bank, mask_areas, report, stacked, verify_lines


def check_reuse():
    def available(df, group, scope):
        return ("06" if group == "no_mask" and len(scope) == 4 else "missing"), None

    with patch("psci.controls.origin", available):
        normal = list(inventory(None))
        nested = list(inventory(None, True))
        assert sum(t[2] == "missing" for t in normal) == 5
        assert sum(t[2] == "missing" for t in nested) == 25
        assert len({(g, s) for g, s, _ in nested}) == len(nested) == 30
    with patch("psci.controls.origin", return_value=("08", None)), \
         patch("psci.controls.fit_masks") as mask, patch("psci.controls.train_variant") as mri:
        ensure_controls(None, None, None, True)
        mask.assert_not_called()
        mri.assert_not_called()


def check_report_modes():
    # MRI_C5_nested 在两条可选配对中分别位于左侧、右侧。
    df = pd.DataFrame({"id": [f"H{i:04d}" for i in range(10)],
                       "fold": np.repeat(np.arange(1, 6), 2), "label": [0, 1] * 5})
    names = ("M1", "M3", "M5", "mask_only", "no_mask", "area_C5",
             "MRI_C5_mean", "full_C5_mean", "mask_C5_mean")
    p = {name: np.tile([.2, .8], 5) for name in names}
    optional = {("MRI_C5_nested", "M1"), ("M5", "MRI_C5_nested")}
    with patch.object(pd.DataFrame, "to_csv"):
        _, default = report(df, p, np.arange(10), Path("."))
        p["MRI_C5_nested"] = np.tile([.8, .2], 5)
        _, nested = report(df, p, np.arange(10), Path("."))
    base = set(zip(default.model, default.reference))
    assert len(default) == len(base) == 10 and not base.intersection(optional)
    assert ("M5", "area_C5") in base and ("MRI_C5_mean", "M1") in base
    assert len(nested) == 12 and set(zip(nested.model, nested.reference)) == base | optional
    assert nested.loc[nested.model == "MRI_C5_nested", "delta_auc"].item() == -1.
    assert nested.loc[nested.reference == "MRI_C5_nested", "delta_auc"].item() == 1.


def check_nested():
    rng = np.random.default_rng(73)
    df = pd.DataFrame(rng.normal(size=(50, 7)), columns=C7)
    df["fold"] = np.repeat(np.arange(1, 6), 10)
    df["id"] = [f"H{i:04d}" for i in range(len(df))]
    df["label"] = np.tile([0, 1], 25)
    df.loc[::6, "age"] = np.nan
    test = df.fold == 1
    values = {s: {pid: float(rng.random()) for pid in df.id.iloc[rows(df, ALL-s)]}
              for s in scopes() if len(s) < 5}
    changed = df.copy()
    changed.loc[test, "label"] = 1 - df.loc[test, "label"]
    other = {s: {pid: 1-p if 1 in s else p for pid, p in v.items()} for s, v in values.items()}
    # 同时改留出折标签、所有曾见过留出折的模型输出。该折的结果与选参必须不变。
    with patch.dict(P, {"C": [.003, .1]}):
        p, settings = stacked(df, values)
        q, new_settings = stacked(changed, other)
        np.testing.assert_allclose(p[test], q[test], atol=1e-9)
        assert settings[0] == new_settings[0]
        scores, _ = stacked(df, area_bank(df, np.arange(1, 51)))
        assert scores.shape == (50,) and np.isfinite(scores).all()
        values[ALL-{1}][df.id.iloc[12]] = .4
        try:
            stacked(df, values)
        except ValueError:
            pass
        else:
            raise AssertionError("混入训练患者的融合输入必须拒绝")
    verify_lines(pd.DataFrame(dict(id=["A"], M3=[.5], M5=[expit(.3)])), {"A": [-.2, 1.]})


class TinyBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 2048, 1, stride=8), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, x):
        return self.body(x.flatten(0, 1)).reshape(len(x), x.shape[1], 2048)


def check_maps():
    np.testing.assert_allclose(shapley3(np.arange(8)/10), [.1, .2, .4])
    np.testing.assert_allclose(shapley3([0]*7 + [1]), [1/3]*3)
    set_seed(56)
    image = np.zeros((4, 3, 64, 64), np.float32)
    image[:, :, 17:48, 17:48] = .8
    image[:, :, :3, :3] = .05
    m = np.zeros_like(image)
    m[:, 0, 22:28, 23:29] = 1
    m[:, 1, 30:32, 30:32] = 1
    np.testing.assert_allclose(mask_areas(m[None]), [4 * 40 * P["spacing_mm"]**2])
    keep = head_envelope(image)
    assert keep[:, 32, 32].all() and not keep[:, 0, 0].any()
    heat = np.zeros_like(keep, float)
    assert spatial(heat, keep, ~keep, m.any(1))["outside_peak"] is None
    heat[0, 0, 0] = 1
    assert spatial(heat, keep, ~keep, m.any(1))["outside_mass"] == 1
    dev = device()
    body = TinyBody().to(dev).requires_grad_(False).eval()
    head = init_heads(dev)["attention"].eval()
    x, mask = (torch.tensor(a[None], device=dev) for a in (image, m))
    with torch.no_grad():
        assert MaskOnly().eval().to(dev)(mask).shape == (1,)
        p = head(body(x), mask).sigmoid().item()
    row = SimpleNamespace(id="H0000", fold=2, label=0, M3=p, M5=expit(-.3 + .6*p),
                          M3_threshold=.5, M5_threshold=.5)
    buf = BytesIO()
    result = analyze(body, head, row, image, m, (-.3, .6), None, buf)
    assert buf.getvalue().startswith(b"\x89PNG")
    for model in ("M3", "M5"):
        assert abs(result[model+"_label_3"]) < 1e-7
        assert np.isclose(result[model+"_mask_effect"],
                          sum(result[f"{model}_label_{i}"] for i in range(1, 4)))
    assert all(p.grad is None for p in head.parameters())


if __name__ == "__main__":
    check_report_modes()
    check_reuse()
    check_nested()
    check_maps()
    print("08 合成检查通过，覆盖缓存跳过、训练隔离、面积、空图、双向热图及三类标注贡献。")
