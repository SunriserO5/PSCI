"""用留出患者的外层模型做 Grad-CAM 和四层权重分析。"""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .ablation import GROUPS, channels, explain_head, image_oof, scope_record
from .core import ALL, FIT, OUT, bind, code_id, cohort, digest, fingerprint, prediction_vector, require
from .folds import image_scores, load_bank, rows
from .fusion import check_lock, fit_one, inputs
from .outer import backbone, checked_plan, device

FUSION = {"M5": "M3", "M7": "M3", "M8": "no_attention"}
CATEGORIES = ("TP", "TN", "FP", "FN")
COLORS = {"TP": "#11796c", "TN": "#2767ae", "FP": "#b36a12", "FN": "#b8414c"}


def select_cases(table, per_group=1, ids=None):
    require(table.id.is_unique and per_group >= 1 and isinstance(per_group, int), "检查病例或每类选取数")
    table = table.copy()
    positive = table.probability >= table.threshold
    table["category"] = np.where(table.label == 1, np.where(positive, "TP", "FN"),
                                 np.where(positive, "FP", "TN"))
    if ids is not None:
        require(len(ids) and len(ids) == len(set(ids)) and set(ids) <= set(table.id), "研究编号缺失、重复或无效")
        return table.set_index("id", drop=False).loc[list(ids)].reset_index(drop=True)
    ordered = table.sort_values("id")
    return pd.concat([ordered[ordered.category == k].head(per_group) for k in CATEGORIES],
                     ignore_index=True)


def prediction_table(df, model, policy):
    if model not in FUSION:
        require(model in GROUPS, "未知影像模型")
        return image_oof(df, model, policy)
    # 仅使用 03 的本院 OOF。全本院拟合的逻辑回归不能代替各外折的融合器。
    check_lock()
    table = pd.read_csv(FIT / "oof.csv", float_precision="round_trip")
    selected = table.loc[table.model == model].sort_values("id").reset_index(drop=True)
    keys = ["id", "fold", "label"]
    require(selected[keys].equals(df[keys]), "03 与当前患者清单或折号不符")
    return selected


def fusion_terms(df, model, fold, bank, table):
    """按 03 的候选集和训练范围重建外折逻辑回归，验证该折每一人的概率和阈值。"""
    scope = ALL - {fold}
    local = {origin: rec for origin, rec in bank.items() if origin <= scope}
    empty = pd.DataFrame(index=df.index)  # 融合模型不使用 MIRP 列
    saved, prob = fit_one(model, df, empty, local, scope)
    ref = table.loc[table.fold == fold]
    require(np.allclose(prob, ref.probability, atol=1e-7, rtol=0)
            and np.allclose(saved["threshold"], ref.threshold, atol=1e-7, rtol=0),
            "重建的外折融合结果与 03 不符，不能用于解释")
    scores = image_scores(df, local, scope, {fold})
    x = inputs(model, df.iloc[rows(df, {fold})], empty, scores)
    estimator = saved["model"]
    transform, lr = estimator.steps[0][1], estimator.steps[1][1]
    require(x.columns[0] == "image_probability" and list(lr.classes_) == [0, 1], "影像列或类别顺序不符")
    values = transform.transform(x) * lr.coef_[0]
    terms = pd.DataFrame(values, index=ref.id, columns=x.columns)
    terms["intercept"] = float(lr.intercept_[0])
    logit = terms.sum(axis=1)
    require(np.allclose(torch.sigmoid(torch.tensor(logit.to_numpy())).numpy(), prob, atol=1e-7),
            "融合贡献分解未复现分类概率")
    slope = float(lr.coef_[0, 0] / transform.steps[-1][1].scale_[0])
    offset = logit.to_numpy() - slope * x.image_probability.to_numpy()
    return terms, dict(zip(ref.id, zip(offset, [slope] * len(ref))))


@torch.enable_grad()
def grad_cam(body, head, images, masks, group, fusion=None):
    """单个患者。对 layer4 输出建立梯度，保留四层注意力耦合和融合系数方向。"""
    require(not body.training and not head.training and len(images) == 1, "请使用单例与评估模式")
    x = channels(images, group)
    with torch.no_grad():
        normalized = (x.flatten(0, 1) - body.mean) / body.std
        features = body.body[:-1](normalized)
    # Frozen.forward 是 no_grad，梯度从平均池化之前的卷积特征重新开始。
    features = features.detach().requires_grad_(True)
    pooled = body.body[-1](features).flatten(1).unsqueeze(0)
    captured = []
    hook = None
    if head.attention is not None:
        def capture(module, args, out):
            captured.append(out.detach().softmax(1)[0, :, 0])
        hook = head.attention.register_forward_hook(capture)
    try:
        raw = head(pooled, None if group == "no_mask" else masks)[0]
    finally:
        if hook is not None:
            hook.remove()
    weights = captured[0] if captured else raw.new_full((images.shape[1],), 1 / images.shape[1])
    score = raw if fusion is None else float(fusion[0]) + float(fusion[1]) * raw.sigmoid()
    gradient, = torch.autograd.grad(score, features)
    cam = (features.detach() * gradient.mean((-2, -1), keepdim=True)).sum(1, keepdim=True).relu()
    cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    peak = cam.max().item()
    if peak > 0:
        cam = cam / peak
    require(torch.isfinite(cam).all().item() and torch.isfinite(weights).all().item() and
            abs(weights.sum().item() - 1) < 1e-5, "热图或注意力权重无效")
    return (cam.cpu().numpy(), weights.cpu().numpy(), raw.detach().sigmoid().item(),
            score.detach().sigmoid().item(), peak)


def draw_case(path, patient, original, cam, weights, group):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    colors = LinearSegmentedColormap.from_list("response", ["#503589", "#ab2872", "#fa603a", "#ffe772"])
    channels_shown = {"t1": [0], "t2": [1], "dwi": [2]}.get(group, [0, 1, 2])
    names = ["T1-FLAIR", "T2", "DWI"]
    n = len(channels_shown) + 1
    fig = plt.figure(figsize=(11, 2.38*n + 2.05), facecolor="white")
    grid = fig.add_gridspec(n + 1, 4, height_ratios=[.25] + [1]*n, wspace=.045, hspace=.06,
                            left=.115, right=.975, top=.90, bottom=.078)
    fig.text(.024, .965, f"{patient.model}    /    {patient.id}    /    Fold {patient.fold}",
             weight="bold", fontsize=15, color="#15364a", va="center")
    fig.text(.975, .965, patient.category, color=COLORS[patient.category], fontsize=17, ha="right",
             weight="bold", va="center")
    fig.text(.024, .924, f"Label {patient.label}      OOF p = {patient.probability:.4f}      "
             f"Threshold = {patient.threshold:.4f}      Target: low MoCA (class 1)",
             fontsize=10.5, color="#3a5666")
    for s in range(4):
        bar = fig.add_subplot(grid[0, s])
        bar.set(xlim=(0, 1), ylim=(0, 1))
        bar.barh(.16, 1, height=.16, color="#e0e9ea")
        bar.barh(.16, weights[s], height=.16, color="#10877c")
        bar.text(0, .58, f"Slice {s+1}", fontsize=10, weight="bold", color="#15364a")
        bar.text(1, .58, f"{weights[s]:.1%}", ha="right", fontsize=11, color="#087e78")
        bar.axis("off")
        for r, channel in enumerate(channels_shown + [channels_shown[0]]):
            ax = fig.add_subplot(grid[r+1, s])
            ax.imshow(original[s, channel].T, origin="lower", cmap="gray", vmin=0, vmax=1)
            if r == n - 1:
                strength = cam[s].T
                ax.imshow(strength, origin="lower", cmap=colors, vmin=0, vmax=1,
                          alpha=np.clip(strength * 2.5, 0, .80))
            if s == 0:
                ax.text(-.05, .5, "Grad-CAM" if r == n-1 else names[channel], ha="right", va="center",
                        transform=ax.transAxes, weight="bold", fontsize=10, color="#15364a")
            ax.axis("off")
    fig.text(.115, .034, "Positive response  /  shared scale across four slices", color="#40596a", fontsize=10)
    color_ax = fig.add_axes([.68, .038, .28, .012])
    scale = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=colors),
                         cax=color_ax, orientation="horizontal", ticks=[0, .5, 1])
    scale.outline.set_visible(False)
    fig.savefig(path, dpi=160, facecolor="white", format="png")
    plt.close(fig)


def explain(model="M5", *, per_group=1, ids=None, policy="inner"):
    require(model in (*GROUPS, *FUSION), "不支持该模型")
    require(model not in FUSION or policy == "inner", "融合模型只用 03 已锁定的折内阈值")
    df, x, m = cohort("home", arrays=True)
    table = prediction_table(df, model, policy)
    chosen = select_cases(table, per_group, ids)
    print("按原始折外结果选取", {k: int((chosen.category == k).sum()) for k in CATEGORIES})
    group = FUSION.get(model, model)
    body = backbone(df)
    bank = load_bank(df) if model in FUSION else None
    source = {"base": checked_plan(df), "model": model, "policy": policy, "ids": chosen.id.tolist(),
              "code": code_id("explain", "outer", "ablation"),
              "study": digest(FIT / "lock.json") if model in FUSION else None}
    directory = OUT / "explain" / model / fingerprint(source)[:12]
    records, terms, artifacts = [], [], []
    for fold, patients in chosen.groupby("fold"):
        fold = int(fold)
        head, info = explain_head(df, group, fold)
        offsets = {}
        if model in FUSION:
            contributions, offsets = fusion_terms(df, model, fold, bank, table)
            terms.append(contributions.loc[patients.id.tolist()].assign(fold=fold))
        ref = image_oof_for_fold(df, group, fold)
        for row in patients.itertuples():
            i = df.index[df.id == row.id].item()
            require(df.fold.iloc[i] == fold and row.id in ref, "病例与外折权重不一致")
            images = torch.tensor(x[i:i+1], dtype=torch.float32, device=device())
            masks = torch.tensor(m[i:i+1], dtype=torch.float32, device=device())
            cam, weights, raw, predicted, peak = grad_cam(body, head, images, masks, group, offsets.get(row.id))
            # 原训练可能使用 GPU 半精度预测。热图使用单例 float32，单独记录并核对误差。
            require(abs(raw - ref[row.id]) <= .005 and abs(predicted - row.probability) <= .005,
                    f"{row.id} 重算概率与已存预测不匹配，停止导出")
            filename = f"{row.category}_{row.id}"
            artifacts.append((row, i, cam, weights, filename))
            records.append({"id": row.id, "model": model, "category": row.category, "fold": fold,
                            "label": row.label, "probability": row.probability, "threshold": row.threshold,
                            "image_oof": ref[row.id], "image_fp32": raw, "model_fp32": predicted,
                            "cam_peak": peak, "weights_source": info["source"], "head_sha256": info["sha"],
                            "png": filename + ".png",
                            **{f"slice_{j+1}_weight": float(w) for j, w in enumerate(weights)}})
    result = pd.DataFrame(records)
    bind(directory / "source.json", {**source, "heads": result.head_sha256.unique().tolist()})
    for row, i, cam, weights, filename in artifacts:
        draw_case(directory / f"{filename}.png", row, x[i], cam, weights, group)
        np.savez_compressed(directory / f"{filename}.npz", heatmap=cam, attention=weights)
    result.to_csv(directory / "cases.csv", index=False)
    if terms:
        pd.concat(terms).rename_axis("id").to_csv(directory / "logit_contributions.csv")
    print("图表输出", directory)
    return result, directory


def image_oof_for_fold(df, group, fold):
    rec, values = scope_record(df, group, ALL - {fold})
    return dict(zip(rec["target"], prediction_vector(values, len(rec["target"]))))
