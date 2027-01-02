"""本院患者级影像消融。不同组共用 02 折号、训练设置和冻结主干。"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .core import (ALL, NET, OUT, P, SEQUENCES, bind, code_id, cohort, digest,
                   fingerprint, prediction_vector, read, require, write)
from .folds import check_scope, rows, scopes, tag
from .metrics import metrics, youden
from .network import GatedAttention, augment_batch, batch, init_heads, set_seed
from .outer import OUTER, backbone, checked_plan, device, load_head, read_pt, save_pt, train_spec

ABL = OUT / "ablation"
TRAINABLE = (*SEQUENCES, "no_mask")
GROUPS = ("M3", *TRAINABLE, "no_attention")
POLICIES = ("fixed", "inner")


class NoMaskHead(nn.Module):
    """只保留影像投影、四层注意力和分类器，没有标注参数。"""
    def __init__(self, projection):
        super().__init__()
        self.projection = projection
        self.attention = GatedAttention(256, 128)
        self.classifier = nn.Sequential(nn.LayerNorm(256), nn.Dropout(.4), nn.Linear(256, 1))

    def forward(self, features, masks):
        x = self.projection(features)
        return self.classifier((x * self.attention(x).softmax(1)).sum(1)).squeeze(-1)


def new_head(group):
    require(group in TRAINABLE, "该组无需重新训练")
    head = init_heads(device())["attention"]
    if group == "no_mask":
        head = NoMaskHead(head.projection).to(device())
    return head


def channels(x, group):
    if group in SEQUENCES:
        i = SEQUENCES.index(group)
        return x[:, :, i:i+1].expand(-1, -1, 3, -1, -1)
    return x


def variant_input(group, x, m, index, *, training):
    if group == "no_mask":
        images = torch.as_tensor(x[index], dtype=torch.float32, device=device())
        masks = torch.zeros_like(images)
    else:
        images, masks = batch(x, m, index, device())
    if training:
        images, masks = augment_batch(images, masks)
    # 只向主干送入指定单序列，增强后的三个输入通道也完全一致。
    return channels(images, group), None if group == "no_mask" else masks


def train_variant(group, body, x, m, train, y):
    head = new_head(group)
    opt = torch.optim.AdamW(head.parameters(), lr=P["lr"], weight_decay=1e-4)
    weight = max(float((y == 0).sum()) / (y == 1).sum(), 0.5)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight], dtype=torch.float32, device=device()))
    amp = device().type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    for epoch in range(P["epochs"]):
        head.train()
        total = 0.
        order = torch.randperm(len(train)).numpy()
        for start in range(0, len(train), P["batch_size"]):
            loc = order[start:start + P["batch_size"]]
            images, masks = variant_input(group, x, m, train[loc], training=True)
            label = torch.as_tensor(y[loc], device=device(), dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = loss_fn(head(body(images), masks), label)
            require(torch.isfinite(loss).item(), "消融训练损失非有限值")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(loc)
        history.append(total / len(train))
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch+1} loss={history[-1]:.4f}", flush=True)
    return head.eval(), history


@torch.no_grad()
def infer_variant(group, body, head, x, m, test):
    out = []
    size = P["batch_size"]
    head.eval()
    for start in range(0, len(test), size):
        images, masks = variant_input(group, x, m, test[start:start + size], training=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device().type == "cuda"):
            logits = head(body(images), masks)
        out.extend(logits.float().sigmoid().cpu().tolist())
    return prediction_vector(out, len(test)).tolist()


def variant_spec(df, group):
    require(group in TRAINABLE, "未知消融组")
    run = checked_plan(df)
    frozen = read(OUTER / "body.json")
    require(frozen["run"] == run, "冻结主干版本不一致")
    return {"base": run, "body": frozen["sha"], "group": group, "code": code_id("ablation", "outer")}


def scope_record(df, group, scope):
    """返回一份已核对训练/留出患者名单的记录。"""
    require(group in GROUPS and len(scope) in (3, 4) and scope <= ALL, "无效的消融组或训练折")
    filename = f"train_{tag(scope)}.json"
    if group in ("M3", "no_attention"):
        rec = read(NET / filename)
        check_scope(df, scope, rec, checked_plan(df))
        return rec, rec["attention" if group == "M3" else "mean"]
    base = ABL / group
    spec = variant_spec(df, group)
    require(read(base / "plan.json") == spec, "消融配置已变化")
    rec = read(base / filename)
    train = df.id.iloc[rows(df, scope)].tolist()
    test = df.id.iloc[rows(df, ALL - scope)].tolist()
    require(rec["run"] == fingerprint(spec) and rec["folds"] == sorted(scope)
            and rec["train"] == train and rec["target"] == test and set(train).isdisjoint(test)
            and rec["seed"] == P["seed"] + int(tag(scope)), "消融的折号、患者或设置不符")
    prediction_vector(rec["probability"], len(test))
    return rec, rec["probability"]


def train_group(df, x, m, body, group, policy):
    base = ABL / group
    spec = variant_spec(df, group)
    bind(base / "plan.json", spec)
    for scope in scopes():
        if len(scope) != 4 and not (policy == "inner" and len(scope) == 3):
            continue
        path = base / f"train_{tag(scope)}.json"
        weight = base / f"head_{tag(scope)}.pt"
        if path.exists():
            rec, _ = scope_record(df, group, scope)
            if len(scope) == 4:
                require(digest(weight) == rec["weights"], f"{group} 外折权重损坏")
            continue
        tr, te = rows(df, scope), rows(df, ALL - scope)
        print(f"{group} 训练折 {tag(scope)}，训练 {len(tr)} 人，预测 {len(te)} 人", flush=True)
        seed = P["seed"] + int(tag(scope))
        set_seed(seed)
        head, history = train_variant(group, body, x, m, tr, df.label.iloc[tr].to_numpy())
        rec = {"run": fingerprint(spec), "seed": seed, "folds": sorted(scope),
               "train": df.id.iloc[tr].tolist(), "target": df.id.iloc[te].tolist(),
               "loss": history, "probability": infer_variant(group, body, head, x, m, te)}
        if len(scope) == 4:
            rec["weights"] = save_pt(weight, head.state_dict())
        write(path, rec)


def explain_head(df, group, fold):
    if group in ("M3", "no_attention"):
        return load_head(df, fold, "attention" if group == "M3" else "mean")
    scope = ALL - {fold}
    rec, _ = scope_record(df, group, scope)
    head = new_head(group)
    head.load_state_dict(read_pt(ABL / group / f"head_{tag(scope)}.pt", rec["weights"]))
    return head.eval(), {"source": "original", "sha": rec["weights"]}


def image_oof(df, group, policy):
    require(policy in POLICIES, "阈值策略仅支持 fixed 或 inner")
    parts = []
    for k in sorted(ALL):
        scope = ALL - {k}
        rec, p = scope_record(df, group, scope)
        part = df.iloc[rows(df, {k})][["id", "fold", "label"]].copy()
        require(rec["target"] == part.id.tolist(), "预测行顺序异常")
        threshold = .5
        if policy == "inner":
            # 对训练集每一行，影像网络都没有见过该行所在折，也没有见过第 k 折。
            inner = {}
            for j in sorted(scope):
                record, scores = scope_record(df, group, scope - {j})
                mapping = dict(zip(record["target"], scores))
                for key in df.id.iloc[rows(df, {j})]:
                    inner[key] = mapping[key]
            tr = df.iloc[rows(df, scope)]
            threshold = youden(tr.label.to_numpy(), tr.id.map(inner).to_numpy())
        parts.append(part.assign(model=group, probability=p, threshold=threshold))
    out = pd.concat(parts).sort_index()
    require(out.id.tolist() == df.id.tolist(), "折外预测缺失或重复")
    return out


def summarize_images(frames, folder):
    parts, overall, comparison = [], [], []
    ref = frames[0]
    for frame in frames:
        key = frame.model.iloc[0]
        require(frame[["id", "label", "fold"]].equals(ref[["id", "label", "fold"]]), "消融病例不一致")
        by_fold = []
        for k, subset in frame.groupby("fold"):
            row = metrics(subset.label, subset.probability, subset.threshold)
            by_fold.append(row["auc"])
            parts.append(dict(model=key, fold=k, threshold=subset.threshold.iloc[0], **row))
        row = metrics(frame.label, frame.probability, frame.threshold)
        overall.append(dict(model=key, mean_fold_auc=np.mean(by_fold), **row))
        if key == "M3":
            continue
        old_error = (ref.probability >= ref.threshold) != ref.label
        new_error = (frame.probability >= frame.threshold) != frame.label
        diff = {f"delta_{k}": row[k] - overall[0][k] for k in
                ("auc", "accuracy", "sensitivity", "specificity", "brier", "fn", "fp")}
        comparison.append(dict(model=key, reference="M3", corrected=int((old_error & ~new_error).sum()),
                               new_errors=int((~old_error & new_error).sum()), **diff))
    tables = pd.DataFrame(overall), pd.DataFrame(comparison)
    folder.mkdir(exist_ok=True, parents=True)
    for name, table in zip(("metrics", "comparisons", "fold_metrics", "oof"),
                           (*tables, pd.DataFrame(parts), pd.concat(frames, ignore_index=True))):
        table.to_csv(folder / f"{name}.csv", index=False)
    return tables


def run_ablation(groups=TRAINABLE, policy="fixed"):
    groups = tuple(groups)
    require(set(groups) <= set(TRAINABLE) and len(groups) == len(set(groups)) and policy in POLICIES,
            "请检查分组和阈值策略。M3 与 no_attention 会自动加入。")
    if groups:
        df, x, m = cohort("home", arrays=True)
        require(read(NET / "plan.json") == train_spec(df), "请沿用 02 的训练环境和硬件类型")
        body = backbone(df, create=True)
        for group in groups:
            train_group(df, x, m, body, group, policy)
    else:
        df = cohort("home")
    variants = ["M3", "no_attention", *(g for g in TRAINABLE if g in groups)]
    folder = ABL / "reports" / policy / ("_".join(variants[2:]) or "pooling")
    bind(folder / "plan.json", {"base": checked_plan(df), "groups": variants, "policy": policy,
                               "code": code_id("metrics", "ablation", "outer")})
    frames = [image_oof(df, key, policy) for key in variants]
    print("消融结果", folder)
    return summarize_images(frames, folder)
