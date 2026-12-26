"""原 02 的冻结 ResNet50、标注分支、门控注意力和成对增强。"""
import random
import numpy as np
import torch
import torchvision
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms.functional import affine
from torchvision.transforms import InterpolationMode

from .core import ALL, NET, P, bind, cohort, digest, fingerprint, prediction_vector, read, require, write
from .folds import ARMS, check_scope, plan, rows, scopes, tag


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GatedAttention(nn.Module):
    def __init__(self, features, hidden=128):
        super().__init__()
        self.value = nn.Linear(features, hidden)
        self.gate = nn.Linear(features, hidden)
        self.score = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.score(torch.tanh(self.value(x)) * torch.sigmoid(self.gate(x)))


class MaskEncoder(nn.Module):
    def __init__(self, features=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.GroupNorm(8, 128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, features),
            nn.LayerNorm(features), nn.GELU(), nn.Dropout(.3))

    def forward(self, x):
        return self.net(x.float())

def augment_batch(images: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out_images = images.clone()
    out_masks = masks.clone()
    B = images.shape[0]
    for b in range(B):
        angle = random.uniform(-6.0, 6.0)
        translate = (random.uniform(-6.0, 6.0), random.uniform(-6.0, 6.0))
        scale = random.uniform(0.96, 1.04)
        # 四层复用同一几何变换。一次处理四层，避免逐层构造采样网格。
        transform = dict(angle=angle, translate=translate, scale=scale, shear=0.0, fill=0.0)
        out_images[b] = affine(images[b], interpolation=InterpolationMode.BILINEAR, **transform)
        out_masks[b] = affine(masks[b].float(), interpolation=InterpolationMode.NEAREST, **transform)

    jitter = 0.9 + 0.2 * torch.rand(B, 1, 1, 1, 1, device=out_images.device)
    out_images = out_images * jitter
    if random.random() < 0.5:
        out_images = out_images + torch.randn_like(out_images) * 0.008
    out_images = out_images.clamp(0.0, 1.0)
    return out_images, out_masks


class Frozen(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.body = nn.Sequential(*list(resnet50(weights=weights).children())[:-1])
        self.body.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()

    @torch.no_grad()
    def forward(self, images):
        if self.training:
            raise ValueError("冻结主干必须处于 eval 模式")
        batch, layers = images.shape[:2]
        x = (images.flatten(0, 1) - self.mean) / self.std
        return self.body(x).reshape(batch, layers, 2048)


class PatientHead(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(2048, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.3))
        self.mask = MaskEncoder(64)
        self.classifier = nn.Sequential(nn.LayerNorm(320), nn.Dropout(.4), nn.Linear(320, 1))
        self.attention = GatedAttention(320) if attention else None

    def forward(self, features, masks):
        b, s = features.shape[:2]
        lesion = self.mask(masks.flatten(0, 1)).reshape(b, s, 64)
        x = torch.cat((self.projection(features), lesion), dim=-1)
        pooled = x.mean(1) if self.attention is None else (x * self.attention(x).softmax(1)).sum(1)
        return self.classifier(pooled).squeeze(-1)


def init_heads(device):
    heads = nn.ModuleDict({arm: PatientHead(arm == "attention") for arm in ARMS})
    # 初始化时两组共有层一致，之后独立优化，禁止一组损失更新另一组参数。
    for name in ("projection", "mask", "classifier"):
        getattr(heads["mean"], name).load_state_dict(getattr(heads["attention"], name).state_dict())
    return heads.to(device)


def batch(x, m, indices, device):
    return tuple(torch.as_tensor(arr[indices], device=device, dtype=torch.float32) for arr in (x, m))


@torch.no_grad()
def infer(body, heads, x, m, indices, device):
    heads.eval()
    outputs = {arm: [] for arm in ARMS}
    size = P["batch_size"]
    for start in range(0, len(indices), size):
        images, masks = batch(x, m, indices[start:start + size], device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            features = body(images)
            for arm in ARMS:
                logits = heads[arm](features, masks)
                outputs[arm].extend(logits.float().sigmoid().cpu().tolist())
    return outputs


def fit_pair(body, x, m, train, y, device):
    heads = init_heads(device)
    opts = {k: torch.optim.AdamW(heads[k].parameters(), lr=P["lr"], weight_decay=1e-4) for k in ARMS}
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ratio = max(float((y == 0).sum()) / (y == 1).sum(), .5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], dtype=torch.float32, device=device))
    size = P["batch_size"]
    history = []
    for epoch in range(1, P["epochs"] + 1):
        order = torch.randperm(len(train)).numpy()
        total = dict.fromkeys(ARMS, 0.0)
        for start in range(0, len(order), size):
            loc = order[start:start + size]
            images, masks = augment_batch(*batch(x, m, train[loc], device))
            label = torch.as_tensor(y[loc], dtype=torch.float32, device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                features = body(images)
            for arm in ARMS:
                opt = opts[arm]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = criterion(heads[arm](features, masks), label)
                require(torch.isfinite(loss).item(), "训练损失无效")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(heads[arm].parameters(), 1.0)
                scaler.step(opt)
                total[arm] += loss.item() * len(loc)
            scaler.update()
        history.append({k: v / len(train) for k, v in total.items()})
        if epoch == 1 or epoch % 5 == 0 or epoch == P["epochs"]:
            print(f"  epoch {epoch} loss", history[-1], flush=True)
    return heads.eval(), history


def train_all():
    df, x, m = cohort("home", arrays=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = {"plan": plan(df), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "device": device.type}
    bind(NET / "plan.json", spec)
    run_id = fingerprint(spec)
    body = None
    for i, scope in enumerate(scopes(), 1):
        path = NET / f"train_{tag(scope)}.json"
        if path.exists():
            check_scope(df, scope, read(path), run_id)
            print(i, "复用", tag(scope))
            continue
        if body is None:
            body = Frozen(pretrained=True).to(device)
        tr, te = rows(df, scope), rows(df, ALL - scope)
        print(f"{i}/26 训练折 {tag(scope)}，{len(tr)} 人，设备 {device}", flush=True)
        seed = P["seed"] + int(tag(scope))
        set_seed(seed)
        heads, history = fit_pair(body, x, m, tr, df.label.iloc[tr].to_numpy(), device)
        record = {"run": run_id, "folds": sorted(scope), "train": df.id.iloc[tr].tolist(),
                  "target": df.id.iloc[te].tolist(), "seed": seed, "loss": history,
                  **infer(body, heads, x, m, te, device)}
        if scope == ALL:
            tmp = NET / "final.pt.tmp"
            torch.save({"run": run_id, "body": body.state_dict(), "heads": heads.state_dict()}, tmp)
            tmp.replace(NET / "final.pt")
            record["weights"] = digest(NET / "final.pt")
        check_scope(df, scope, record, run_id)
        write(path, record)
    return {"scopes": i, "device": device.type, "final": str(NET / "final.pt")}


def predict_external(x, m):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(NET / "final.pt", map_location="cpu", weights_only=True)
    require(saved["run"] == fingerprint(read(NET / "plan.json")), "网络训练来源不匹配")
    body, heads = Frozen(pretrained=False), init_heads(device)
    body.load_state_dict(saved["body"])
    heads.load_state_dict(saved["heads"])
    results = infer(body.to(device), heads, x, m, np.arange(len(x)), device)
    return {k: prediction_vector(values, len(x)) for k, values in results.items()}
