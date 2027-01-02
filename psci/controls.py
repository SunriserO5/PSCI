"""08 的新训练范围。只读 02、06，训练缓存与报告分开，默认只训练标注模型。"""
import numpy as np
import torch
from torch import nn

from .ablation import ABL, infer_variant, new_head, scope_record, train_variant, variant_spec
from .core import (ALL, NET, OUT, P, bind, code_id, digest, fingerprint, prediction_vector,
                   read, require, write)
from .folds import rows, scopes, tag
from .network import GatedAttention, MaskEncoder, augment_batch, set_seed
from .outer import backbone, checked_plan, device, read_pt, save_pt, train_spec

ROOT08 = OUT / "supplement08"
CACHE = ROOT08 / "training"


class MaskOnly(nn.Module):
    """只接收四层三类标注，保留原来的标注编码器、层间门控及分类器。"""
    def __init__(self):
        super().__init__()
        self.mask = MaskEncoder(64)
        self.attention = GatedAttention(64)
        self.classifier = nn.Sequential(nn.LayerNorm(64), nn.Dropout(.4), nn.Linear(64, 1))

    def forward(self, m):
        x = self.mask(m.flatten(0, 1)).reshape(*m.shape[:2], 64)
        return self.classifier((x * self.attention(x).softmax(1)).sum(1)).squeeze(-1)


def batches(m, idx, augment=False):
    for start in range(0, len(idx), P["batch_size"]):
        part = idx[start:start + P["batch_size"]]
        masks = torch.as_tensor(m[part], dtype=torch.float32, device=device())
        if augment:
            # 沿用 02 同步的四层仿射与最近邻插值。占位图无任何 MRI 像素。
            _, masks = augment_batch(torch.zeros_like(masks[:, :, :1]), masks)
        yield part, masks


def fit_masks(m, tr, y):
    model = MaskOnly().to(device())
    opt = torch.optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=1e-4)
    amp = device().type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ratio = max(float((y[tr] == 0).sum()) / (y[tr] == 1).sum(), .5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], device=device()))
    losses = []
    for epoch in range(P["epochs"]):
        total = 0.
        for ix, masks in batches(m, tr[torch.randperm(len(tr)).numpy()], augment=True):
            target = torch.as_tensor(y[ix], dtype=torch.float32, device=device())
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = criterion(model(masks), target)
            require(torch.isfinite(loss).item(), "Mask Only 损失无效")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(ix)
        losses.append(total / len(tr))
        if (epoch + 1) % 5 == 0:
            print(f"  Mask Only epoch {epoch+1} loss {losses[-1]:.4f}", flush=True)
    return model.eval(), losses


@torch.no_grad()
def predict_masks(head, m, te):
    return [p for _, masks in batches(m, te) for p in head(masks).sigmoid().cpu().tolist()]


def origin(df, group, scope):
    """已有 06 优先。06 只允许三折、四折记录，二折仅由 08 生成。"""
    require(scope <= ALL and ((group == "mask_only" and len(scope) == 4) or
            (group == "no_mask" and 2 <= len(scope) <= 4)), "训练组合越界")
    name = f"train_{tag(scope)}.json"
    if group == "no_mask" and len(scope) >= 3 and (ABL / group / name).exists():
        rec, values = scope_record(df, group, scope)
        return "06", values
    require(group != "no_mask" or len(scope) < 4, "缺少 06 的 no_mask 外折记录，08 不会偷偷重训")
    path = CACHE / group / name
    if not path.exists():
        if (path.parent / f"head_{tag(scope)}.json").exists():
            return "inference", None
        return "missing", None
    spec = training_plan(df, group)
    require(read(path.parent / "plan.json") == spec, "08 训练版本不符")
    rec = read(path)
    require(all(rec[k] == v for k, v in record_keys(df, scope, spec).items()), "08 折号或患者范围不符")
    require(rec["checksum"] == fingerprint({k: v for k, v in rec.items() if k != "checksum"}),
            "08 预测文件校验失败")
    prediction_vector(rec["probability"], len(rec["target"]))
    require(digest(path.with_suffix(".pt")) == rec["weights"], f"{group} 权重不匹配")
    return "08", rec["probability"]


def training_plan(df, group):
    spec = {"base": checked_plan(df), "model": group, "code": code_id("controls", "outer")}
    if group == "no_mask":
        spec["06"] = variant_spec(df, group)
    return spec


def record_keys(df, scope, spec):
    return dict(run=fingerprint(spec), folds=sorted(scope), seed=P["seed"] + int(tag(scope)),
                train=df.id.iloc[rows(df, scope)].tolist(), target=df.id.iloc[rows(df, ALL-scope)].tolist())


def inventory(df, nested=False):
    for scope in scopes():
        if len(scope) == 4:
            yield "mask_only", scope, origin(df, "mask_only", scope)[0]
        if len(scope) == 4 or (nested and 2 <= len(scope) <= 3):
            yield "no_mask", scope, origin(df, "no_mask", scope)[0]


def ensure_controls(df, x, m, nested=False):
    """按训练折集合去重。训练结束即存权重，推理被中断也可以单独续算。"""
    tasks = [t for t in inventory(df, nested) if t[2] in ("missing", "inference")]
    if not tasks:
        print("所有请求的训练组合均可复用。")
        return
    require(read(NET / "plan.json") == train_spec(df), "请使用原 study01 的 02 算力环境")
    body = backbone(df) if any(g == "no_mask" for g, _, _ in tasks) else None
    for i, (group, scope, _) in enumerate(tasks, 1):
        folder = CACHE / group
        spec = training_plan(df, group)
        bind(folder / "plan.json", spec)
        path = folder / f"train_{tag(scope)}.json"
        weights = path.with_suffix(".pt")
        rec = record_keys(df, scope, spec)
        tr, te = rows(df, scope), rows(df, ALL-scope)
        print(f"[{i}/{len(tasks)}] {group} 训练折 {tag(scope)}，留出 {len(te)} 人", flush=True)
        set_seed(rec["seed"])
        marker = folder / f"head_{tag(scope)}.json"
        if marker.exists():
            saved = read(marker)
            require(saved["source"] == rec, "待续算的权重来源不符")
            head = MaskOnly().to(device()) if group == "mask_only" else new_head(group)
            head.load_state_dict(read_pt(weights, saved["sha"]))
            head.eval()
            history = saved["loss"]
        else:
            require(not weights.exists(), f"{weights.name} 缺少来源记录，请核查未完成的保存")
            if group == "mask_only":
                head, history = fit_masks(m, tr, df.label.to_numpy())
            else:
                head, history = train_variant(group, body, x, m, tr, df.label.iloc[tr].to_numpy())
            saved = dict(source=rec, sha=save_pt(weights, head.state_dict()), loss=history)
            write(marker, saved)
        rec["weights"] = saved["sha"]
        p = (predict_masks(head, m, te) if group == "mask_only"
             else infer_variant(group, body, head, x, m, te))
        rec.update(loss=history, probability=prediction_vector(p, len(te)).tolist())
        write(path, dict(rec, checksum=fingerprint(rec)))


def control_scores(df, group, nested=False):
    values = {}
    for s in scopes():
        if len(s) == 4 or (nested and len(s) in (2, 3)):
            _, pred = origin(df, group, s)
            require(pred is not None, f"缺少 {group} 的 {tag(s)} 折结果")
            values[s] = dict(zip(df.id.iloc[rows(df, ALL-s)], pred))
    return values
