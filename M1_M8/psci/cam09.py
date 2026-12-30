"""09 只读 study01 的本院外折权重。一次前向、一次特征求导，比较三层和两种坐标。"""
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch.nn import functional as F

from .audit_maps import head_envelope, previous_maps, spatial
from .core import (ALL, DATA, FIT, NET, OUT, P, bind, code_id, cohort, digest, fingerprint,
                   prediction_vector, read, require, write)
from .explain import select_cases
from .folds import check_scope, rows, tag
from .outer import OUTER, backbone, baseline, checked_plan, device, fold_meta, load_head

STRIDES = {"layer2": 8, "layer3": 16, "layer4": 32}
VIEWS = ("L4_legacy", "L4_center", "L3_center", "L2_center")
KEYS = ["id", "fold", "label"]


def _training_mean(df, fold, study):
    """07 的影像项 = slope × (M3 概率 − 该外折训练列均值)。只读原三折概率。"""
    scope = ALL - {fold}
    samples = []
    for j in sorted(scope):
        origin = scope - {j}
        path = NET / f"train_{tag(origin)}.json"
        require(digest(path) == study["fold_files"][path.name], "三折预测与 03 研究锁不符")
        record = read(path)
        check_scope(df, origin, record, checked_plan(df))
        saved = dict(zip(record["target"], record["attention"]))
        samples.extend(saved[pid] for pid in df.id.iloc[rows(df, {j})])
    return float(np.mean(prediction_vector(samples, len(rows(df, scope)))))


def _slopes(df, table, selected, old, study):
    """只需要 M5 logit 对影像概率的导数，临床项及截距的梯度为零。"""
    requested = set(selected.fold)
    stamp = digest(FIT / "lock.json")
    for file in sorted((OUT / "supplement08" / "fusion").glob("m5_lines_*.json")):
        rec = read(file)
        if rec["spec"]["study"] != stamp:
            continue
        checksum = rec.pop("checksum")
        require(checksum == fingerprint(rec), "08 融合参数校验失败")
        lines = rec["lines"]
        require(set(lines) == set(df.id), "08 融合参数患者不完整")
        pred = [expit(lines[r.id][0] + lines[r.id][1]*r.M3) for r in table.itertuples()]
        require(np.allclose(pred, table.M5, atol=1e-7, rtol=0), "08 参数不能复现 03 概率")
        slopes = {}
        for k in requested:
            vals = [lines[pid][1] for pid in df.loc[df.fold == k, "id"]]
            require(np.isfinite(vals).all() and np.allclose(vals, vals[0]), "同一外折的融合斜率不一致")
            slopes[k] = float(vals[0])
        return slopes, "08"

    # 没有 08 时，不调用 07 的 fusion_terms 或 08 的 fusion_lines，二者都可能启动拟合。
    by_id = table.set_index("id")
    slopes, means = {}, {}
    for folder in sorted({file.parent for file, _ in old.values()}):
        file = folder / "logit_contributions.csv"
        if not file.is_file():
            continue
        terms = pd.read_csv(file, float_precision="round_trip")
        require(terms.id.is_unique, "07 贡献表患者重复")
        for r in terms.itertuples():
            if r.id not in old or old[r.id][0].parent != folder or r.fold not in requested:
                continue
            ref = by_id.loc[r.id]
            score = r.intercept + r.image_probability + r.age + r.education + r.nihss + r.hcy + r.ua
            require(r.fold == ref.fold and abs(expit(score)-ref.M5) <= 1e-7, "07 贡献与 03 不符")
            if r.fold not in means:
                means[r.fold] = _training_mean(df, r.fold, study)
            delta = ref.M3 - means[r.fold]
            if abs(delta) <= 1e-7:
                continue
            value = float(r.image_probability / delta)
            require(np.isfinite(value) and np.isclose(slopes.get(r.fold, value), value, atol=1e-6),
                    "07 同一外折的影像系数不一致")
            slopes[r.fold] = value
    missing = sorted(requested - set(slopes))
    require(not missing, f"留出折 {missing} 缺少已存 M5 系数。请复制原 07 或 08 结果，"
            "或明确选择 TARGET='M3' 对比影像模型。09 不会补训。")
    return slopes, "07"


def prepare(target="M5", per_group=1, ids=None, all_cases=False):
    require(OUT.name == "study01", "09 只读取 config.json 指向的 study01")
    require(target in ("M3", "M5") and not (all_cases and ids is not None), "请检查目标及选例设置")
    df, x, m = cohort("home", arrays=True)
    require(P["size"] == 512 and df.id.str.fullmatch(r"H[0-9]+").all(), "09 需要本院 512 网格")
    lock = read(FIT / "lock.json")
    study = lock["study"]
    require(digest(FIT / "oof.csv") == lock["files"]["oof.csv"]
            and digest(DATA / "home" / "manifest.json") == study["home"]
            and digest(NET / "plan.json") == study["network_plan"]
            and digest(OUTER / "body.pt") == read(OUTER / "body.json")["sha"],
            "原研究数据、预测或主干不匹配")
    data = pd.read_csv(FIT / "oof.csv", float_precision="round_trip")
    table = df[KEYS].copy()
    for name in ("M3", "M5"):
        group = data[data.model == name].sort_values("id").reset_index(drop=True)
        require(group[KEYS].equals(df[KEYS]), f"{name} 编号、分折或标签不符")
        table[name] = prediction_vector(group.probability, len(df))
        table[name+"_threshold"] = prediction_vector(group.threshold, len(df))
    # 两种目标均按原 M5 分类选例，让同一行始终对应同一个人。
    choose = table.assign(probability=table.M5, threshold=table.M5_threshold)
    selected = select_cases(choose, per_group, df.id.tolist() if all_cases else ids).reset_index(drop=True)
    for k, part in selected.groupby("fold"):
        k = int(k)
        rec = baseline(df, k)
        meta = fold_meta(df, k, rec)
        name = f"train_{tag(ALL-{k})}.json"
        require(digest(NET / name) == study["fold_files"][name] and meta["max_error"]["attention"] <= 1e-5
                and digest(OUTER / f"fold_{k}.pt") == meta["sha"], f"第 {k} 折缺少可信权重")
        scores = dict(zip(rec["target"], rec["attention"]))
        require(np.allclose(part.id.map(scores), part.M3, atol=1e-7, rtol=0), "M3 外折预测不符")
    old = previous_maps(df, table) if target == "M5" else {}
    if target == "M5":
        slopes, source = _slopes(df, table, selected, old, study)
    else:
        slopes, source = {}, "M3"
    print("解释目标", target, "来源", source, "与 07 对照", int(selected.id.isin(old).sum()), "例")
    return df, x, m, selected, target, slopes, source, old


@torch.enable_grad()
def activations(body, head, images, masks, slope):
    """torchvision ResNet50 的 body[5:8] 为 layer2、3、4，最后一层为全局平均池化。"""
    require(not body.training and not head.training and len(body.body) == 9
            and images.shape == masks.shape and images.shape[:3] == (1, 4, 3), "网络或输入结构不匹配")
    with torch.no_grad():
        x = (images.flatten(0, 1) - body.mean) / body.std
        z = body.body[:6](x)
    a2 = z.detach().requires_grad_(True)
    a3 = body.body[6](a2)
    a4 = body.body[7](a3)
    pooled = body.body[8](a4).flatten(1).unsqueeze(0)
    attention = []

    def capture(module, args, output):
        attention.append(output.detach().softmax(1)[0, :, 0].cpu().numpy())

    hook = head.attention.register_forward_hook(capture)
    try:
        logit = head(pooled, masks)[0]
    finally:
        hook.remove()
    score = logit if slope is None else float(slope) * logit.sigmoid()
    features = (a2, a3, a4)
    grads = torch.autograd.grad(score, features)
    native = {}
    for (name, stride), f, grad in zip(STRIDES.items(), features, grads):
        cam = (f.detach() * grad.mean((-2, -1), keepdim=True)).sum(1).relu()
        require(tuple(d*stride for d in cam.shape[-2:]) == tuple(images.shape[-2:])
                and torch.isfinite(cam).all().item(), f"{name} 的热图网格异常")
        native[name] = cam
    weights = attention[0]
    require(np.isfinite(weights).all() and np.isclose(weights.sum(), 1), "切片权重错误")
    return native, weights, float(logit.detach().sigmoid().item())


def center_sample(cam, stride):
    """零基像素坐标。标准 ResNet50 奇数核和对称 padding 给出中心 i×stride。"""
    h, w = cam.shape[-2:]
    yy = torch.arange(h*stride, device=cam.device, dtype=cam.dtype) * (2./((h-1)*stride)) - 1.
    xx = torch.arange(w*stride, device=cam.device, dtype=cam.dtype) * (2./((w-1)*stride)) - 1.
    y, x = torch.meshgrid(yy, xx, indexing="ij")
    grid = torch.stack([x, y], dim=-1).unsqueeze(0).expand(len(cam), -1, -1, -1)
    # 出最后采样中心的窄边延用边缘值。与旧图一样，不清零任何颅外响应。
    return F.grid_sample(cam[:, None], grid, mode="bilinear", padding_mode="border",
                         align_corners=True)[:, 0]


def views(native):
    l4 = native["layer4"]
    legacy = F.interpolate(l4[:, None], scale_factor=32, mode="bilinear", align_corners=False)[:, 0]
    maps = {"L4_legacy": legacy}
    for layer in ("layer4", "layer3", "layer2"):
        maps[f"L{layer[-1]}_center"] = center_sample(native[layer], STRIDES[layer])
    return {k: a.cpu().numpy() for k, a in maps.items()}


def relative(a):
    high = float(a.max())
    return a / high if high > 0 else a


def check_previous(old, legacy, weights):
    if old is None:
        return None
    with np.load(old[0], allow_pickle=False) as npz:
        expected = npz["heatmap"]
        require(expected.shape == legacy.shape and np.allclose(weights, npz["attention"], atol=1e-5),
                "07 热图形状或注意力不匹配")
        error = float(np.max(np.abs(relative(legacy) - expected)))
    require(error <= 1e-3, f"未复现 07 的原插值热图，最大绝对误差 {error:.5f}。请检查原算力环境")
    return error


def measure(maps, image, masks, keep):
    """所有统计基于未遮挡的全图。半径以每层估计的头部区域几何中心为原点。"""
    roi = masks.any(axis=1)
    low = image.max(axis=1) <= .05
    coords = np.indices(keep.shape[1:], dtype=np.float32)
    radius = []
    for region in keep:
        cx, cy = np.argwhere(region).mean(axis=0)
        radius.append(np.hypot(coords[0]-cx, coords[1]-cy)*P["spacing_mm"])
    radius = np.stack(radius)
    results = []
    for name, a in maps.items():
        cam = relative(a)
        for level in range(5):
            sl = slice(None) if level == 0 else slice(level-1, level)
            c = cam[sl]
            fields = spatial(c, keep[sl], low[sl], roi[sl])
            mass = c.sum(dtype=float)
            fields["radius_mm"] = float((radius[sl]*c).sum(dtype=float)/mass) if mass else None
            fields["outside_area"] = float((~keep[sl]).mean())
            fields["roi_area"] = float(roi[sl].mean())
            fields.update(peak_slice=None, peak_x=None, peak_y=None)
            if mass:
                i, x, y = np.unravel_index(c.argmax(), c.shape)
                fields.update(peak_slice=level or int(i+1), peak_x=int(x), peak_y=int(y))
            results.append(dict(view=name, slice=level, **fields))
    return results


def draw(path, record, native, maps, image, masks, keep, weights):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    color = LinearSegmentedColormap.from_list("cam09", ["#503589", "#ab2872", "#fa603a", "#ffe772"])
    titles = [("Reference", "T1-FLAIR"), ("L4 native", "16 × 16"),
              ("L4 legacy", "07 bilinear"), ("L4 centers", "stride 32"),
              ("L3 centers", "stride 16"), ("L2 centers", "stride 8")]
    fig, panels = plt.subplots(6, 4, figsize=(11.2, 15.8), facecolor="white")
    fig.subplots_adjust(left=.152, right=.977, top=.905, bottom=.058, wspace=.022, hspace=.028)
    fig.text(.034, .965, f"{record['target']}   /   {record['id']}    ·    Fold {record['fold']}",
             size=16, weight="bold", color="#133548")
    fig.text(.975, .965, f"M5 group    {record['category']}", ha="right",
             color="#14695f", weight="bold", size=12)
    fig.text(.034, .941, f"Target   low MoCA     |     M3 OOF  {record['M3']:.4f}     "
             f"M5 OOF  {record['M5']:.4f}     M5 threshold  {record['threshold']:.4f}     "
             "All slices shown in the input orientation", size=10, color="#365567")
    # 同一层的四张切片共用色阶。L4 三行均以插值前的峰值为 1。
    high = float(native["layer4"].max()) or 1.
    base = native["layer4"]/high
    panels_data = [maps[v]/high if v.startswith("L4") else relative(maps[v]) for v in VIEWS]
    for s in range(4):
        panels[0, s].set_title(f"Slice {s+1}     {weights[s]:.1%}", size=11, weight="bold",
                               color="#126457", pad=8)
        for r, (title, caption) in enumerate(titles):
            ax = panels[r, s]
            ax.axis("off")
            if r == 1:
                ax.imshow(base[s].T, origin="lower", cmap=color, vmin=0, vmax=1, interpolation="nearest")
            else:
                ax.imshow(image[s, 0].T, origin="lower", cmap="gray", vmin=0, vmax=1)
                if r == 0:
                    for arr, col in ((keep[s], "#53f2c0"), (masks[s].any(0), "#ffc352")):
                        if arr.any() and not arr.all():
                            ax.contour(arr.T, levels=[.5], colors=[col], linewidths=.7)
                else:
                    heat = panels_data[r-2][s].T
                    ax.imshow(heat, origin="lower", cmap=color, vmin=0, vmax=1,
                              alpha=np.clip(heat * 2.5, 0, .8), interpolation="nearest")
            if s == 0:
                ax.text(-.08, .56, title, transform=ax.transAxes, ha="right", size=11,
                        color="#133548", weight="bold")
                ax.text(-.08, .44, caption, transform=ax.transAxes, ha="right", size=9, color="#54707c")
    fig.text(.035, .031, "Reference only    Green = estimated head outline    Gold = mask union", size=9)
    fig.text(.035, .016, "One scale per layer across four slices. No background clipping.", size=9)
    bar = fig.add_axes([.7, .03, .274, .009])
    fig.colorbar(plt.cm.ScalarMappable(cmap=color), cax=bar, orientation="horizontal", ticks=[0, .5, 1])
    try:
        fig.savefig(path, format="png", dpi=145, facecolor="white")
    finally:
        plt.close(fig)


def render_one(body, head, row, image, masks, slope, old, target, directory):
    args = [torch.tensor(a[None], dtype=torch.float32, device=device()) for a in (image, masks)]
    native_t, weights, prob = activations(body, head, *args, slope)
    require(abs(prob-row.M3) <= .005, f"{row.id} FP32 与原 M3 折外概率不一致")
    maps = views(native_t)
    error = check_previous(old, maps["L4_legacy"], weights)
    native = {name: value.cpu().numpy() for name, value in native_t.items()}
    keep = head_envelope(image)
    sizes = keep.mean(axis=(1, 2))
    qc = bool((masks.any(1) & ~keep).any() or sizes.min() < .15 or sizes.max() > .85)
    record = dict(id=row.id, fold=int(row.fold), category=row.category, target=target,
                  M3=float(row.M3), M5=float(row.M5), threshold=float(row.M5_threshold),
                  M3_fp32=prob, slope=slope, max_error_07=error, review_outline=qc)
    png = directory / f"{row.id}.png"
    npz = directory / f"{row.id}.npz"
    draw(png, record, native, maps, image, masks, keep, weights)
    # 仅存无损小网格，四幅大图可由 views 重建，避免重复保存 512 网格。
    np.savez_compressed(npz, **native, attention=weights)
    return dict(case=record, metrics=measure(maps, image, masks, keep),
                png=digest(png), npz=digest(npz))


def summarize(results, directory):
    cases = pd.DataFrame([rec["case"] for rec in results])
    measurements = pd.DataFrame([dict(id=rec["case"]["id"], **v) for rec in results for v in rec["metrics"]])
    patient = measurements[measurements["slice"] == 0].copy()
    slices = measurements[measurements["slice"] != 0].copy()
    cols = ["outside_mass", "outside_peak", "roi_mass", "low_mass", "radius_mm"]
    for name in cols:
        patient[name] = pd.to_numeric(patient[name])
    summary = patient.groupby("view", sort=False)[["outside_area", "roi_area", *cols]].mean()
    summary.insert(0, "nonempty", patient.groupby("view").outside_mass.count())
    summary.insert(0, "n", len(cases))
    before = patient[patient["view"] == "L4_legacy"].set_index("id")
    after = patient[patient["view"] == "L4_center"].set_index("id")
    paired = (after[cols] - before[cols]).add_prefix("delta_").reset_index()
    for name, data in (("cases", cases), ("by_slice", slices), ("by_patient", patient),
                       ("summary", summary.reset_index()), ("alignment_delta", paired)):
        data.to_csv(directory / f"{name}.csv", index=False)
    return cases, summary, paired


def run(prepared):
    df, x, m, selected, target, slopes, source, old = prepared
    indices = dict(zip(df.id, df.index))
    spec = {"study": digest(FIT / "lock.json"), "target": target, "source": source,
            "code": code_id("cam09", "audit_maps", "explain", "outer"),
            "body": digest(OUTER / "body.json"), "strides": STRIDES}
    cache = OUT / "visual09" / target / fingerprint(spec)[:12]
    bind(cache / "source.json", spec)
    directory = cache / "cases"
    directory.mkdir(exist_ok=True)
    body, results = None, {}
    for k, group in selected.groupby("fold"):
        k = int(k)
        head = None
        reused = 0
        for row in group.itertuples():
            prev = old.get(row.id)
            slope = slopes[k] if target == "M5" else None
            key = fingerprint({"id": row.id, "source": spec, "fold": k, "slope": slope,
                               "head": digest(OUTER / f"fold_{k}.json"),
                               "reference": digest(prev[0]) if prev else None})
            marker = directory / f"{row.id}.json"
            if marker.is_file():
                saved = read(marker)
                signature = saved.pop("checksum")
                require(fingerprint(saved) == signature, f"{row.id} 缓存记录损坏")
                if saved["key"] == key and all((directory / f"{row.id}.{ext}").is_file()
                        and digest(directory / f"{row.id}.{ext}") == saved[ext] for ext in ("png", "npz")):
                    results[row.id] = saved
                    reused += 1
                    continue
            if body is None:
                body = backbone(df, create=False).requires_grad_(False)
            if head is None:
                head, _ = load_head(df, k, "attention")
                head.requires_grad_(False)
            i = indices[row.id]
            result = render_one(body, head, row, x[i].astype(np.float32), m[i], slope, prev, target, directory)
            result["key"] = key
            write(marker, dict(result, checksum=fingerprint(result)))
            results[row.id] = result
        print(f"留出折 {k} 完成 {len(group)} 人，复用 09 图 {reused} 人", flush=True)
    ordered = [results[pid] for pid in selected.id]
    report = cache / "reports" / fingerprint([v["key"] for v in ordered])[:12]
    bind(report / "selection.json", {"ids": selected.id.tolist(), "target": target})
    return (*summarize(ordered, report), report, directory)
