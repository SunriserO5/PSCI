"""12 的标注网络。三种编码器共享 08 的四层门控、分类头、批处理与训练设置。"""
from functools import partial

import torch
import torchvision
from torch import nn
from torchvision.models import resnet18

from .controls import MaskOnly, batches, fit_masks, predict_masks, record_keys
from .core import (ALL, OUT, P, bind, code_id, digest, fingerprint, prediction_vector,
                   read, require, write)
from .folds import rows, scopes, tag
from .network import set_seed
from .outer import device, read_pt, save_pt

ROOT12 = OUT / "mask12"
ARMS = ("CNN3", "LiteRes", "ResNet18")


def conv(in_ch, out_ch, stride, kernel=3):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2, bias=False),
                         nn.GroupNorm(8, out_ch))


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.main = nn.Sequential(conv(in_ch, out_ch, 2), nn.ReLU(), conv(out_ch, out_ch, 1))
        self.shortcut = conv(in_ch, out_ch, 2, kernel=1)

    def forward(self, x):
        return (self.main(x) + self.shortcut(x)).relu()


def make_model(arm):
    require(arm in ARMS, "未知标注网络")
    model = MaskOnly()
    if arm == "CNN3":
        return model
    # 先初始化与 08 相同的注意力、分类器，再单独初始化编码器。
    # 恢复 CPU 随机数状态，避免不同网络参数量改变同一折的患者随机顺序。
    with torch.random.fork_rng(devices=[]):
        if arm == "LiteRes":
            layers = [conv(3, 32, 2), nn.ReLU(), DownBlock(32, 64), DownBlock(64, 128),
                      nn.AdaptiveAvgPool2d(1)]
            width = 128
        else:
            # 标注为三个二值通道，不载入自然图像权重。与两组对照统一使用 GroupNorm。
            net = resnet18(weights=None, norm_layer=partial(nn.GroupNorm, 8))
            layers = list(net.children())[:-1]
            width = net.fc.in_features
        model.mask = nn.Sequential(*layers, nn.Flatten(), nn.Linear(width, 64),
                                   nn.LayerNorm(64), nn.GELU(), nn.Dropout(.3))
    return model


def train(arm, masks, tr, y):
    if arm == "CNN3":
        return fit_masks(masks, tr, y)
    # 与 controls.fit_masks 相同，保留原模块不变，使 08 指纹及已有权重仍然有效。
    model = make_model(arm).to(device())
    opt = torch.optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=1e-4)
    amp = device().type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ratio = max(float((y[tr] == 0).sum()) / (y[tr] == 1).sum(), .5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], device=device()))
    losses = []
    for epoch in range(P["epochs"]):
        total = 0.
        for ix, batch in batches(masks, tr[torch.randperm(len(tr)).numpy()], augment=True):
            target = torch.as_tensor(y[ix], dtype=torch.float32, device=device())
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = criterion(model(batch), target)
            require(torch.isfinite(loss).item(), f"{arm} 损失非有限")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(ix)
        losses.append(total / len(tr))
        if (epoch + 1) % 5 == 0:
            print(f"  {arm} epoch {epoch+1} loss {losses[-1]:.4f}", flush=True)
    return model.eval(), losses


def training_spec(study):
    return dict(study=study, params={k: P[k] for k in ("lr", "epochs", "batch_size", "seed")},
                code=code_id("mask12", "controls", "network", "outer", "folds"),
                torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                device=device().type)


def jobs(nested):
    for scope in scopes():
        if len(scope) == 4 or (nested and len(scope) in (2, 3)):
            for arm in ARMS:
                yield arm, scope


def _verify(path, expected):
    data = read(path)
    checksum = data.pop("checksum")
    require(fingerprint(data) == checksum and data["source"] == expected,
            f"{path.name} 的来源、患者或训练折不匹配")
    return data


def access(df, masks, spec, prior, arm, scope, *, execute=False):
    """先检查缓存。只有显式 execute=True 才能拟合。预测中断可从已提交的权重恢复。"""
    require(arm in ARMS and scope < ALL and len(scope) in (2, 3, 4), "训练范围错误")
    tr, te = rows(df, scope), rows(df, ALL - scope)
    if arm == "CNN3" and len(scope) == 4 and scope in prior:
        return "08", prediction_vector(prior[scope], len(te))
    folder = ROOT12 / "training" / fingerprint(spec)[:16] / arm
    path = folder / f"train_{tag(scope)}.json"
    marker = folder / f"head_{tag(scope)}.json"
    weights = path.with_suffix(".pt")
    source = dict(arm=arm, **record_keys(df, scope, spec))
    require(not set(source["train"]).intersection(source["target"]), "训练患者与留出患者重复")
    if path.exists():
        rec = _verify(path, source)
        require(weights.is_file() and digest(weights) == rec["weights"], f"{arm} 权重缺失或损坏")
        return "12", prediction_vector(rec["probability"], len(te))
    if marker.exists():
        rec = _verify(marker, source)
        require(weights.is_file() and digest(weights) == rec["weights"], "未完成的权重校验失败")
        if not execute:
            return "predict", None
        model = make_model(arm)
        model.load_state_dict(read_pt(weights, rec["weights"]))
        model = model.to(device()).eval()
    else:
        if not execute:
            return "train", None
        bind(folder / "plan.json", spec)
        set_seed(source["seed"])
        model, losses = train(arm, masks, tr, df.label.to_numpy(dtype=int))
        rec = dict(source=source, loss=losses, weights=save_pt(weights, model.state_dict()))
        write(marker, dict(rec, checksum=fingerprint(rec)))
    scores = prediction_vector(predict_masks(model, masks, te), len(te))
    rec["probability"] = scores.tolist()
    write(path, dict(rec, checksum=fingerprint(rec)))
    return "12", scores
