"""08 折外干预与解释。固定模型和临床变量，在同一份 FP32 输入上作配对比较。"""
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.special import expit

from .controls import ROOT08
from .core import (ALL, FIT, OUT, P, bind, code_id, digest, fingerprint, read, require, write)
from .explain import grad_cam
from .metrics import metrics
from .outer import OUTER, backbone, checked_plan, device, load_head
from .study08 import KEYS, fusion_lines

COLORS = ("#00d8ee", "#f7bf37", "#d890ff")


def head_envelope(images):
    """每层三序列并集的最大连通区，闭运算、填洞并外扩 5 mm。估计头部外缘，不作脑实质分割。"""
    keep = []
    for signal in images.max(axis=1):
        binary = ndimage.binary_closing(signal > .10, iterations=3)
        labels, count = ndimage.label(binary, structure=np.ones((3, 3)))
        require(count > 0, "未检出头部，请检查四层输入")
        region = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
        filled = ndimage.binary_fill_holes(region)
        keep.append(ndimage.distance_transform_edt(~filled) * P["spacing_mm"] <= 5.)
    return np.stack(keep)


def spatial(cam, keep, low, roi):
    require(cam.shape == keep.shape == roi.shape == low.shape and np.isfinite(cam).all()
            and cam.min() >= 0 and cam.max() <= 1, "热图尺寸或数值异常")
    total = cam.sum(dtype=float)
    # 全空图没有热峰；JSON 用 null，统计时不让 argmax 的第一个像素冒充热峰。
    peak = np.unravel_index(cam.argmax(), cam.shape) if total else None
    result = {"empty": int(not total)}
    for name, region in (("outside", ~keep), ("low", low), ("roi", roi)):
        result[name + "_mass"] = float(cam[region].sum(dtype=float) / total) if total else None
        result[name + "_peak"] = int(region[peak]) if total else None
    return result


def shapley3(scores):
    """三类标注的全部八种组合精确分解。位 0、1、2 分别为标签 1、2、3。"""
    require(len(scores) == 8 and np.isfinite(scores).all(), "标注子集评分异常")
    phi = []
    for i in range(3):
        diffs = 0.
        for n, weight in enumerate((1/3, 1/6, 1/3)):
            for group in combinations([j for j in range(3) if j != i], n):
                s = sum(1 << j for j in group)
                diffs += weight * (scores[s | (1 << i)] - scores[s])
        phi.append(float(diffs))
    require(np.isclose(sum(phi), scores[7] - scores[0], atol=1e-7), "标注贡献分解错误")
    return phi


@torch.no_grad()
def interventions(body, head, images, masks, keep, line):
    # 仅改变 MRI 背景时保留原标注。标注子集实验共享同一份原图特征。
    feats = body(images)
    raw = []
    for subset in range(8):
        flags = masks.new_tensor([(subset >> j) & 1 for j in range(3)]).view(1, 1, 3, 1, 1)
        raw.append(head(feats, masks * flags).sigmoid().item())
    foreground = images * torch.as_tensor(keep, device=images.device)[None, :, None]
    bg_removed = head(body(foreground), masks).sigmoid().item()
    bias, slope = line
    result = {}
    for model, scores, change in (("M3", raw, bg_removed),
                                  ("M5", expit(bias + slope * np.asarray(raw)), expit(bias + slope * bg_removed))):
        result[model + "_fp32"] = float(scores[7])
        result[model + "_bg_removed"] = float(change)
        result[model + "_bg_delta"] = float(change - scores[7])
        result[model + "_mask_empty"] = float(scores[0])
        result[model + "_mask_effect"] = float(scores[7] - scores[0])
        for i, phi in enumerate(shapley3(scores), 1):
            result[f"{model}_label_{i}"] = phi
    return result


def previous_maps(df, table):
    """复用 07 中同一锁、同一外折权重和相同解释代码生成的 M5 正类图。"""
    found = {}
    expected = code_id("explain", "outer", "ablation")
    lookup = table.set_index("id")
    study, base = digest(FIT / "lock.json"), checked_plan(df)
    for path in sorted((OUT / "explain" / "M5").glob("*/source.json")):
        src = read(path)
        if (src.get("model"), src.get("policy"), src.get("study"), src.get("base"), src.get("code")) != (
                "M5", "inner", study, base, expected):
            continue
        if not (path.parent / "cases.csv").is_file():
            continue
        cases = pd.read_csv(path.parent / "cases.csv", float_precision="round_trip")
        for r in cases.itertuples():
            require(r.id in lookup.index and r.id in src["ids"] and r.model == "M5", "07 病例来源异常")
            ref = lookup.loc[r.id]
            info = read(OUTER / f"fold_{r.fold}.json")
            require(r.fold == ref.fold and r.label == ref.label and r.head_sha256 == info["sha"]
                    and abs(r.probability-ref.M5) < 1e-7 and abs(r.image_oof-ref.M3) < 1e-7
                    and abs(r.threshold-ref.M5_threshold) < 1e-7, "07 的折号、权重或预测不一致")
            file = path.parent / f"{r.category}_{r.id}.npz"
            if file.is_file():
                found.setdefault(r.id, (file, float(r.cam_peak)))
    return found


def draw_audit(path, record, original, masks, keep, cams, weights):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    r = record
    fig, axes = plt.subplots(4, 4, figsize=(10, 11), gridspec_kw={"hspace": .03, "wspace": .03})
    fig.subplots_adjust(left=.11, right=.97, bottom=.13, top=.88)
    fig.text(.05, .96, f"M5   /   {r['id']}    Fold {r['fold']}    {r['category']}", weight="bold", size=15)
    fig.text(.05, .925, f"OOF {r['M5']:.3f}    threshold {r['M5_threshold']:.3f}     "
             f"FP32 {r['M5_fp32']:.3f}    outside removed {r['M5_bg_removed']:.3f}    "
             f"empty mask {r['M5_mask_empty']:.3f}", size=10)
    for s in range(4):
        axes[0, s].set_title(f"Slice {s+1}    {weights[s]:.1%}", size=10)
        for i, name in enumerate(("T1 + labels", "Kept input", "Low MoCA", "Opposite")):
            ax = axes[i, s]
            ax.axis("off")
            view = original[s, 0] * keep[s] if i == 1 else original[s, 0]
            ax.imshow(view.T, origin="lower", cmap="gray", vmin=0, vmax=1)
            if i >= 2:
                strength = cams[i-2][s].T
                ax.imshow(strength, origin="lower", cmap="inferno", norm=Normalize(0, 1),
                          alpha=np.minimum(strength * 1.8, .82))
            if i == 0:
                for j, color in enumerate(COLORS):
                    if masks[s, j].any():
                        ax.contour(masks[s, j].T, levels=[.5], colors=[color], linewidths=.85)
            elif keep[s].any() and not keep[s].all():
                ax.contour(keep[s].T, levels=[.5], colors=["#76e0ac"], linewidths=.65)
            if s == 0:
                ax.text(-.04, .5, name, va="center", ha="right", transform=ax.transAxes, size=9)
    fig.text(.11, .094, "Mask contributions to M5 probability, relative to empty mask", size=10)
    for j, color in enumerate(COLORS, 1):
        fig.text(.11 + .265*(j-1), .063, f"Label {j}    {100*r[f'M5_label_{j}']:+.2f} pp",
                 bbox=dict(facecolor=color, linewidth=0, alpha=.6, pad=4), size=10)
    fig.text(.11, .026, "Green = estimated head boundary. Both CAMs share one scale across all slices. T1 shown.", size=9)
    try:
        fig.savefig(path, dpi=125, format="png", facecolor="white")
    finally:
        plt.close(fig)


def analyze(body, head, row, image, mask, line, old, path):
    images = torch.as_tensor(image[None], device=device(), dtype=torch.float32)
    masks = torch.tensor(mask[None], device=device(), dtype=torch.float32)
    keep = head_envelope(image)
    low = image.max(axis=1) <= .05
    roi = mask.any(axis=1)
    result = interventions(body, head, images, masks, keep, line)
    positive = row.M5 >= row.M5_threshold
    category = ("TP" if positive else "FN") if row.label else ("FP" if positive else "TN")
    sizes = keep.mean(axis=(1, 2))
    result.update(id=row.id, fold=int(row.fold), label=int(row.label), category=category,
                  M5=float(row.M5), M3=float(row.M3), M5_threshold=float(row.M5_threshold),
                  M3_threshold=float(row.M3_threshold), outside_fraction=float((~keep).mean()),
                  roi_fraction=float(roi.mean()), low_fraction=float(low.mean()),
                  roi_outside_px=int((roi & ~keep).sum()),
                  qc_flag=int((roi & ~keep).any() or sizes.min() < .15 or sizes.max() > .85))
    for key in ("M3", "M5"):
        require(abs(result[key+"_fp32"] - result[key]) <= .005, f"{row.id} {key} 未复现原预测")
        t = result[key+"_threshold"]
        result[key+"_bg_flip"] = int((result[key+"_fp32"] >= t) != (result[key+"_bg_removed"] >= t))
    # 相反类别取负 logit 后再做 ReLU；同一病例按两个方向的原始最大值共同缩放。
    neg, weights, raw, inv, n_peak = grad_cam(body, head, images, masks, "M3", tuple(-v for v in line))
    require(abs(raw-result["M3_fp32"]) < 1e-5 and abs(1-inv-result["M5_fp32"]) < 1e-5,
            "反向解释与原预测不符")
    if old:
        with np.load(old[0], allow_pickle=False) as cached:
            pos, orig_weights, p_peak = cached["heatmap"], cached["attention"], old[1]
    else:
        pos, orig_weights, _, _, p_peak = grad_cam(body, head, images, masks, "M3", line)
    require(np.allclose(weights, orig_weights, atol=1e-5) and np.isfinite([n_peak, p_peak]).all()
            and min(n_peak, p_peak) >= 0, "两种方向的解释不匹配")
    result.update(reused_07=int(bool(old)), pos_scale=p_peak, neg_scale=n_peak)
    result.update({f"slice_{i+1}": float(w) for i, w in enumerate(weights)})
    for name, cam in (("pos", pos), ("neg", neg)):
        result.update({name+"_"+k: v for k, v in spatial(cam, keep, low, roi).items()})
    scale = max(p_peak, n_peak) or 1.
    draw_audit(path, result, image, mask, keep, (pos*(p_peak/scale), neg*(n_peak/scale)), weights)
    return result


def summarize_cases(frame, folder):
    summaries, shifts = [], []
    for group, data in [("all", frame), *frame.groupby("category")]:
        item = dict(group=group, n=len(data), qc_review=int(data.qc_flag.sum()),
                    mean_outside=data.outside_fraction.mean(), mean_low=data.low_fraction.mean(),
                    mean_roi=data.roi_fraction.mean())
        for side in ("pos", "neg"):
            item[side+"_nonempty"] = int((data[side+"_empty"] == 0).sum())
            for region in ("outside", "low", "roi"):
                for kind in ("mass", "peak"):
                    key = f"{side}_{region}_{kind}"
                    item[key] = pd.to_numeric(data[key]).mean()
        for key in ("M3", "M5"):
            for term in ("mask_effect", "label_1", "label_2", "label_3"):
                v = data[key+"_"+term]
                item[key+"_"+term+"_mean"] = v.mean()
                item[key+"_"+term+"_abs"] = v.abs().mean()
        summaries.append(item)
    for key in ("M3", "M5"):
        base = metrics(frame.label, frame[key+"_fp32"], frame[key+"_threshold"])
        delta = frame[key+"_bg_delta"]
        after = metrics(frame.label, frame[key+"_bg_removed"], frame[key+"_threshold"])
        shifts.append(dict(model=key, n=len(frame), auc_before=base["auc"], auc_after=after["auc"],
                           delta_auc=after["auc"]-base["auc"], mean_delta=delta.mean(),
                           mean_abs_delta=delta.abs().mean(), p95_abs_delta=delta.abs().quantile(.95),
                           flipped=int(frame[key+"_bg_flip"].sum()), fn_before=base["fn"],
                           fn_after=after["fn"], fp_before=base["fp"], fp_after=after["fp"]))
    tables = pd.DataFrame(summaries), pd.DataFrame(shifts)
    for filename, data in zip(("summary", "background", "cases"), (*tables, frame)):
        data.to_csv(folder / f"{filename}.csv", index=False)
    return tables


def run_explanations(df, x, m, table):
    require(df[KEYS].equals(table[KEYS]), "解释病例顺序不一致")
    lines = fusion_lines(df, table)
    previous = previous_maps(df, table)
    spec = {"study": digest(FIT / "lock.json"), "lines": fingerprint(lines),
            "heads": [digest(OUTER / f"fold_{k}.json") for k in sorted(ALL)],
            "code": code_id("audit_maps", "explain", "study08", "outer", "ablation")}
    stamp = fingerprint(spec)
    folder = ROOT08 / "explain" / stamp[:12]
    bind(folder / "source.json", spec)
    (folder / "cases").mkdir(exist_ok=True)
    print("可复用的 07 正类图", len(previous), "本院总例数", len(df), "保存到", folder)
    body, results = None, []
    for fold, part in table.groupby("fold"):
        head = None
        reused = 0
        for row in part.itertuples():
            case = folder / "cases" / row.id
            image, data = case.with_suffix(".png"), case.with_suffix(".json")
            if data.exists():
                saved = read(data)
                checksum = saved.pop("checksum")
                require(checksum == fingerprint(saved) and saved["source"] == stamp and
                        saved["values"]["id"] == row.id, f"{row.id} 08 解释记录损坏")
                if image.is_file() and digest(image) == saved["image"]:
                    results.append(saved["values"])
                    reused += 1
                    continue
            if body is None:
                body = backbone(df)
            if head is None:
                head, _ = load_head(df, int(fold), "attention")
            values = analyze(body, head, row, x[row.Index].astype(np.float32), m[row.Index],
                             lines[row.id], previous.get(row.id), image)
            record = dict(source=stamp, image=digest(image), values=values)
            write(data, dict(record, checksum=fingerprint(record)))
            results.append(values)
        print(f"第 {fold} 折 {len(part)} 例完成，其中复用 08 已完成的 {reused} 例", flush=True)
    frame = pd.DataFrame(results).set_index("id").loc[df.id.tolist()].reset_index()
    require(frame[KEYS].equals(df[KEYS]), "解释结果覆盖范围错误")
    summary, shifts = summarize_cases(frame, folder)
    return frame, summary, shifts, folder
