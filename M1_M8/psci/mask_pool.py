"""仅替换 LiteRes 的层间门控，原训练超参数、特征和分类器均保持一致。"""
import torch
from torch import nn

from .controls import batches
from .core import P, require
from .mask12 import make_model
from .outer import device


class EqualWeights(nn.Module):
    def forward(self, features):
        # MaskOnly.forward 仍会执行 softmax，四个零对应 1/4。
        return features.new_zeros((*features.shape[:2], 1))


def mean_model():
    net = make_model("LiteRes")
    net.attention = EqualWeights()
    return net


def train_mean(masks, tr, y):
    net = mean_model().to(device())
    opt = torch.optim.AdamW(net.parameters(), lr=P["lr"], weight_decay=1e-4)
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
                loss = criterion(net(batch), target)
            require(torch.isfinite(loss).item(), "平均池化损失非有限")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(ix)
        losses.append(total / len(tr))
        if (epoch + 1) % 5 == 0:
            print(f"  LiteMean epoch {epoch+1} loss {losses[-1]:.4f}", flush=True)
    return net.eval(), losses
