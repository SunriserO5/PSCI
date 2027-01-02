"""05 解释 M8 的标注输入、四层注意力和临床项。无模型训练。"""
import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from .audit_maps import shapley3
from .baseline import C5, DEST, KEYS, THRESHOLD, final_bundle
from .cam09 import center_sample
from .core import DATA, FIT, bind, code_id, digest, fingerprint, read, require
from .explain import select_cases
from .mask_effects import subsets
from .mask_fusion import locked
from .outer import device


def clinical_terms(study, folder):
    # 03 没有保存逐折 Clinical5 的拟合器。用已保存的全本院模型描述临床系数，不当作折外解释。
    pack = final_bundle(study.df)
    model = pack["models"]["M1"]["model"]
    x = study.df[C5]
    z = model[:-1].transform(x)
    lr = model.steps[-1][1]
    beta = lr.coef_[0]
    terms = z * beta
    require(terms.shape == (len(x), len(C5)) and
            np.allclose(expit(terms.sum(1) + lr.intercept_[0]), model.predict_proba(x)[:, 1]),
            "Clinical5 的对数优势分解不一致")
    full = pd.DataFrame(terms, columns=C5)
    full.insert(0, "id", study.df.id)
    full["intercept"] = lr.intercept_[0]
    full.to_csv(folder / "clinical_full_fit_terms.csv", index=False)
    stats = pd.DataFrame(dict(variable=C5, standardized_coef=beta,
                              mean_abs_logit_term=np.abs(terms).mean(0)))
    stats.to_csv(folder / "clinical_full_fit_summary.csv", index=False)
    return stats


@torch.enable_grad()
def grad_cam(net, mask, clinical):
    # LiteRes 的最后一个残差块，四层同时求导，保留切片注意力对 M8 的影响。
    x = torch.tensor(mask[None], device=device(), dtype=torch.float32, requires_grad=True)
    buf = []
    hook = net.mask[3].register_forward_hook(lambda layer, args, output: buf.append(output))
    try:
        p = .5 * (float(clinical) + net(x)[0].sigmoid())
    finally:
        hook.remove()
    a, = buf
    g, = torch.autograd.grad(p, a)
    native = (a.detach() * g.mean((-2, -1), keepdim=True)).sum(1)
    require(native.shape[0] == 4 and tuple(d * 8 for d in native.shape[-2:]) == mask.shape[-2:]
            and torch.isfinite(native).all().item(), "标注热图维度或数值异常")
    return native, float(p.detach().item())


def draw(path, row, mask, background, scores, maps, weights):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    colors = ("#52e3c1", "#ffc74a", "#ee80ff")
    cmap = LinearSegmentedColormap.from_list("mask", ["#36e4ff", "#436dd3", "#eeeeee",
                                                    "#e85333", "#ffe05a"])
    vmax = float(np.max(np.abs(maps))) or 1.
    fig, axes = plt.subplots(3, 4, figsize=(12, 10))
    fig.subplots_adjust(left=.17, right=.98, top=.84, bottom=.10, hspace=.025, wspace=.018)
    fig.text(.04, .953, f"M8    /    {row.id}    ·    Fold {row.fold}    ·    {row.category}",
             fontsize=16, weight="bold", color="#193e51")
    fig.text(.04, .919, f"Low MoCA     |     Full minus without label 2    "
              f"{100*(scores[7]-scores[5]):+.2f} pp      |     Four slices, one signed scale",
              color="#42566a")
    for j, color in enumerate(colors):
        fig.text(.04, .79-.033*j, f" Label {j+1} ", size=10, color="#143849",
                 bbox=dict(facecolor=color, edgecolor="none"))
    for s in range(4):
        axes[0, s].set_title(f"Slice {s+1}    {weights[s]:.1%}", size=11, color="#136250")
        for r, title in enumerate(["Reference", f"Full mask\nP = {scores[7]:.3f}",
                                   f"Without L2\nP = {scores[5]:.3f}"]):
            ax = axes[r, s]
            ax.axis("off")
            bg = background[s] if background is not None else np.zeros_like(mask[s, 0])
            ax.imshow(bg.astype(np.float32).T, cmap="gray", vmin=0, vmax=1, origin="lower")
            if r == 0:
                for m, col in zip(mask[s], colors):
                    if m.any() and not m.all():
                        ax.contour(m.T, [.5], colors=[col], linewidths=.9)
            else:
                heat = maps[r-1, s].T / vmax
                ax.imshow(heat, cmap=cmap, vmin=-1, vmax=1, origin="lower",
                          alpha=.94*np.sqrt(np.clip(np.abs(heat), 0, 1)), interpolation="nearest")
            if s == 0:
                ax.text(-.07, .45, title, transform=ax.transAxes, ha="right", color="#193e51",
                        size=11, weight="bold")
    fig.text(.035, .052, "Annotation branch   /   Signed Grad-CAM", color="#193e51")
    bar = fig.add_axes([.55, .06, .42, .012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1, 1), cmap=cmap),
                      cax=bar, orientation="horizontal", ticks=[-.7, 0, .7])
    cb.set_ticklabels(["Opposes low MoCA", "0", "Supports low MoCA"])
    try:
        fig.savefig(path, dpi=165, bbox_inches="tight")
    finally:
        plt.close(fig)


def explain(study, per_group=1, ids=None, use_background=True):
    table, lock = locked(study)
    cube, weights, cache = subsets(study, table, lock)
    phi = np.asarray([shapley3(v) for v in cube])
    require(np.allclose(phi.sum(1), cube[:, 7]-cube[:, 0], atol=1e-7), "三通道分解错误")
    chosen = select_cases(table.assign(probability=table.M8, threshold=THRESHOLD), per_group, ids)
    images = None
    path = DATA / "home/images.npy"
    if use_background and path.is_file():
        require(digest(path) == read(DATA / "home/manifest.json")["images"], "底图来源不符")
        images = np.load(path, mmap_mode="r", allow_pickle=False)
        require(images.shape == study.masks.shape, "底图与标注尺寸不一致")
    spec = dict(lock=lock, cache=cache.name, code=code_id("mask_explain", "audit_maps", "cam09"),
                ids=chosen.id.tolist(), background=images is not None)
    folder = DEST / "explain" / fingerprint(spec)[:16]
    bind(folder / "source.json", spec)
    cases = table[KEYS + ["M8"]].copy()
    cases["empty"] = cube[:, 0]
    for j in range(3):
        cases[f"label_{j+1}_pp"] = 100*phi[:, j]
    for j in range(4):
        cases[f"attention_{j+1}"] = weights[:, j]
    cases.to_csv(folder / "cases.csv", index=False)
    summary = pd.DataFrame(dict(label=[1, 2, 3], mean_pp=100*phi.mean(0),
                                mean_abs_pp=100*np.abs(phi).mean(0)))
    summary.to_csv(folder / "label_summary.csv", index=False)
    clinical = None
    if (FIT / "final.joblib").exists():
        clinical = clinical_terms(study, folder)
    else:
        print("未找到原 development/final.joblib，跳过全本院 Clinical5 描述，不重新拟合。")
    indices = dict(zip(table.id, table.index))
    plots = []
    for k, group in chosen.groupby("fold"):
        net = study.folds["LiteRes", int(k)].load().requires_grad_(False)
        for row in group.itertuples():
            i = indices[row.id]
            mask = study.masks[i]
            without = mask.copy()
            without[:, 1] = 0
            raw = []
            for m, bit in ((mask, 7), (without, 5)):
                native, p = grad_cam(net, m, row.M1)
                require(abs(p-cube[i, bit]) <= .001, "热图前向概率与对应干预不一致")
                raw.append(native)
            grid = torch.stack([center_sample(a, 8) for a in raw]).cpu().numpy()
            file = folder / f"{row.category}_{row.id}.png"
            draw(file, row, mask, None if images is None else images[i, :, 0], cube[i], grid, weights[i])
            np.savez_compressed(file.with_suffix(".npz"), full=raw[0].cpu().numpy(),
                                without2=raw[1].cpu().numpy())
            plots.append(file)
    return summary, clinical, plots, folder
