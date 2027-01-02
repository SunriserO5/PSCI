"""算力机可选的 09 合成检查。不读病例，不加载或训练任何研究权重。"""
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from psci.cam09 import STRIDES, VIEWS, activations, center_sample, draw, measure, relative, views
from psci.explain import grad_cam
from psci.network import PatientHead


def check_geometry():
    # 单个热格的中心在 32*i。07 的双线性插值应相对它偏移 15.5 像素。
    for stride in STRIDES.values():
        grid = torch.zeros(1, 16, 16)
        grid[0, 5, 9] = 1
        center = center_sample(grid, stride)[0]
        old = F.interpolate(grid[:, None], scale_factor=stride, mode="bilinear",
                            align_corners=False)[0, 0]
        for cam, offset in [(center, 0), (old, (stride-1)/2)]:
            y, x = torch.meshgrid(torch.arange(cam.size(0)), torch.arange(cam.size(1)), indexing="ij")
            pos = [float((cam.double()*v).sum()/cam.double().sum()) for v in (y, x)]
            np.testing.assert_allclose(pos, [5*stride+offset, 9*stride+offset], atol=1e-4)
        ones = torch.ones(1, 4, 4)
        torch.testing.assert_close(center_sample(ones, stride), torch.ones(1, 4*stride, 4*stride))


def check_forward():
    torch.manual_seed(91)
    # 同样的模块序号、步长、池化和输出维数，避免创建或下载预训练主干。
    body = nn.Module()
    body.body = nn.Sequential(
        nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.Identity(), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
        nn.Identity(), nn.Conv2d(8, 12, 3, 2, 1), nn.Conv2d(12, 16, 3, 2, 1),
        nn.Conv2d(16, 2048, 3, 2, 1), nn.AdaptiveAvgPool2d(1))
    body.register_buffer("mean", torch.zeros(1, 3, 1, 1))
    body.register_buffer("std", torch.ones(1, 3, 1, 1))
    body.requires_grad_(False).eval()
    head = PatientHead(True).requires_grad_(False).eval()
    images = torch.rand(1, 4, 3, 96, 96)
    masks = torch.zeros_like(images)
    masks[:, :, 0, 23:40, 50:61] = 1
    visits = []
    for slope in (None, 1.7, -1.7, 0.):
        visits.clear()
        hook = body.body[0].register_forward_hook(lambda *args: visits.append(1))
        try:
            native, w, p = activations(body, head, images, masks, slope)
        finally:
            hook.remove()
        assert len(visits) == 1 and not head.attention._forward_hooks
        assert all(tuple(native[k].shape) == (4, 96//s, 96//s) for k, s in STRIDES.items())
        maps = views(native)
        fusion = None if slope is None else (.3, slope)
        old, w0, p0, _, _ = grad_cam(body, head, images, masks, "M3", fusion)
        np.testing.assert_allclose(relative(maps["L4_legacy"]), old, atol=1e-6)
        np.testing.assert_allclose(w, w0)
        assert abs(p-p0) < 1e-6 and tuple(maps) == VIEWS
        keep = np.zeros((4, 96, 96), bool)
        keep[:, 13:83, 12:85] = 1
        image, mask = images[0].numpy(), masks[0].numpy()
        rows = measure(maps, image, mask, keep)
        assert len(rows) == 20 and len([r for r in rows if r["slice"] == 0]) == 4
        if slope == 0.:
            assert all(r["empty"] and r["radius_mm"] is None and r["outside_peak"] is None for r in rows)
        if slope == 1.7:
            buf = BytesIO()
            record = dict(target="M5", id="H0000", fold=1, category="TP", M3=p, M5=.6, threshold=.5)
            draw(buf, record, {name: val.numpy() for name, val in native.items()}, maps, image, mask, keep, w)
            assert buf.getvalue().startswith(b"\x89PNG")
    assert not any(p.grad is not None for p in (*body.parameters(), *head.parameters()))


if __name__ == "__main__":
    check_geometry()
    check_forward()
    print("09 合成检查通过。抽样坐标、单次前向、07 一致性、空热图和对照图正常。")
