"""04 和 05 共用同一轮本院折外标注子集干预，不更改临床概率与影像选择。"""
import numpy as np
import pandas as pd
import torch

from .baseline import DEST, KEYS, NAMES
from .controls import batches
from .core import ALL, bind, code_id, digest, fingerprint, prediction_vector, read, require, write
from .mask_fusion import combine, locked, save_report
from .study12 import MEAN, complete

# bit 0 / 1 / 2 对应 Label 1 / 2 / 3。只把要求的四项干预列入 04。
INTERVENTIONS = {"without_L1": 6, "without_L2": 5, "without_L3": 3, "only_L2": 2}
ABL_NAMES = dict(M8=NAMES["M8"], no_CNN="Clinical5", mean_pool="LiteMean + Clinical5",
                 without_L1="Drop label 1", without_L2="Drop label 2", without_L3="Drop label 3",
                 only_L2="Keep label 2 only")
ABL_PAIRS = tuple(("M8", key) for key in ABL_NAMES if key != "M8")


@torch.no_grad()
def _fold_maps(study, k, table):
    idx = study.targets(k)
    net = study.folds["LiteRes", k].load()
    scores = [[] for _ in range(8)]
    attention = []
    for ix, m in batches(study.masks, idx):
        for subset in range(8):
            flags = m.new_tensor([(subset >> j) & 1 for j in range(3)]).view(1, 1, 3, 1, 1)
            hook = None
            if subset == 7:
                def capture(module, inputs, output):
                    attention.extend(output.softmax(1).squeeze(-1).cpu().tolist())
                hook = net.attention.register_forward_hook(capture)
            try:
                p = net(m * flags).sigmoid().cpu().numpy()
            finally:
                if hook is not None:
                    hook.remove()
            scores[subset].extend(p.tolist())
    return dict(ids=table.id.iloc[idx].tolist(), network=scores, attention=attention)


def subsets(study, table, lock):
    spec = dict(lock=lock, code=code_id("mask_effects"), model="M8")
    folder = DEST / "interventions" / fingerprint(spec)[:16]
    bind(folder / "source.json", spec)
    cube = np.empty((len(table), 8))
    weights = np.empty((len(table), 4))
    for k in sorted(ALL):
        idx = study.targets(k)
        path = folder / f"fold_{k}.json"
        new = not path.exists()
        if new:
            data = dict(source=spec, **_fold_maps(study, k, table))
        else:
            data = read(path)
            require(data.pop("checksum") == fingerprint(data), "干预缓存损坏")
        require(data["source"] == spec and data["ids"] == table.id.iloc[idx].tolist(), "干预来源不符")
        p = np.asarray(data["network"], dtype=float).T
        w = np.asarray(data["attention"], dtype=float)
        require(p.shape == (len(idx), 8) and w.shape == (len(idx), 4)
                and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                and (w >= 0).all() and np.allclose(w.sum(1), 1, atol=1e-6), "子集或切片权重异常")
        require(np.allclose(p[:, 7], table.M5.iloc[idx], atol=1e-4, rtol=0), "无法复现 LiteRes 折外预测")
        # 完整分数使用锁定值，消融和分类阈值均与 03 一致。
        cube[idx] = combine(table.M1.to_numpy()[idx, None], p)
        weights[idx] = w
        if new:
            write(path, dict(data, checksum=fingerprint(data)))
        print("留出折", k, "已推理" if new else "已复用", len(idx), "人")
    require(np.allclose(cube[:, 7], table.M8, atol=1e-4, rtol=0), "未复现 M8")
    return cube, weights, folder


def ablation(study):
    table, lock = locked(study)
    require(all((MEAN, k) in study.folds for k in ALL), "请用 include_mean=True 初始化 04")
    cube, _, cache = subsets(study, table, lock)
    complete(study, mean_only=True)
    out = table[KEYS + ["M8"]].copy()
    out["no_CNN"] = table.M1
    out["mean_pool"] = combine(table.M1, study.vector(MEAN))
    for key, group in INTERVENTIONS.items():
        out[key] = prediction_vector(cube[:, group], len(out))
    spec = dict(lock=lock, intervention=cache.name, pooling=study.identity((MEAN,)),
                results=fingerprint(out.to_dict("records")))
    folder = DEST / "ablation" / fingerprint(spec)[:16]
    bind(folder / "source.json", spec)
    summary, changes = save_report(out, folder, ABL_NAMES, ABL_PAIRS)
    return summary, changes, folder
