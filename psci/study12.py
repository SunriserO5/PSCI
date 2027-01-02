"""study02 五折调度。历史网络和报告只读，保留 08、12 的原训练指纹。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import DEST, KEYS, masks_for, references, source_mode, verify_lock
from .controls import CACHE, ROOT08, predict_masks, record_keys, training_plan
from .core import (ALL, FIT, NET, bind, code_id, digest, fingerprint, prediction_vector,
                   read, require, write)
from .folds import rows, tag
from .mask12 import ARMS, ROOT12, make_model, train, training_spec
from .mask_pool import mean_model, train_mean
from .network import set_seed
from .outer import device, read_pt, save_pt

MEAN = "LiteMean"
ARM_IDS = dict(zip(ARMS, ("M4", "M5", "M6")))


@dataclass
class Fold:
    arm: str
    k: int
    source: str
    path: Path = None
    sha: str = None
    p: np.ndarray = None

    @property
    def action(self):
        if self.p is not None:
            return "reuse"
        return "predict" if self.path is not None else "train"

    def load(self):
        require(self.path is not None, f"{self.arm} 第 {self.k} 折只有概率，请接入原权重")
        model = mean_model() if self.arm == MEAN else make_model(self.arm)
        model.load_state_dict(read_pt(self.path, self.sha))
        return model.to(device()).eval()


@dataclass
class Study:
    df: pd.DataFrame
    refs: pd.DataFrame
    masks: np.ndarray
    stamp: str
    folds: dict

    def targets(self, k):
        return rows(self.df, {k})

    def vector(self, arm):
        p = np.full(len(self.df), np.nan)
        for k in sorted(ALL):
            entry = self.folds[arm, k]
            require(entry.p is not None, f"缺少 {arm} 第 {k} 折预测，请运行对应的训练单元格")
            p[self.targets(k)] = entry.p
        return prediction_vector(p, len(p))

    def identity(self, arms):
        return {f"{a}_{k}": dict(weights=self.folds[a, k].sha,
                                 scores=fingerprint(self.folds[a, k].p.tolist()))
                for a in arms for k in sorted(ALL)}


def _checked(path):
    data = read(path)
    require(data.pop("checksum") == fingerprint(data), f"{path.name} 记录校验失败")
    return data


def _remember(store, arm, k, p, label, path=None, sha=None):
    entry = store[arm, k]
    if entry.p is not None and p is not None:
        require(np.allclose(entry.p, p, rtol=0, atol=1e-7), f"{arm} 第 {k} 折的缓存预测冲突")
    if entry.sha is not None and sha is not None:
        require(sha == entry.sha, f"{arm} 第 {k} 折有两套不同权重，需核对版本")
    if path is not None:
        require(digest(path) == sha, f"{path.name} 权重校验失败")
        entry.path, entry.sha, entry.source = path, sha, label
    if entry.p is None and p is not None:
        entry.p = p
        if entry.path is None:
            entry.source = label + " (仅概率)"


def _old_reports(df, stamp, store):
    # 只提取三种网络的折外分数。旧报告校验仍覆盖其原始分数列。
    for root, names in ((ROOT08, {"CNN3": "mask_only"}), (ROOT12, {a: a for a in ARMS})):
        for path in sorted((root / "reports").glob("*/*/oof.csv")):
            spec = read(path.parent / "source.json")
            if spec.get("study", spec.get("training", {}).get("study")) != stamp:
                continue
            length = 12 if root == ROOT08 else 16
            require(fingerprint(spec)[:length] == path.parent.name, "历史报告版本不符")
            table = pd.read_csv(path, float_precision="round_trip")
            columns = [c for c in table if c not in KEYS]
            if root == ROOT08:
                columns = [c for c in columns if c != "area_mm2"]  # 08 哈希只含概率
            require(table[KEYS].equals(df[KEYS]) and
                    fingerprint({c: table[c].tolist() for c in columns}) == spec["scores"],
                    f"{root.name} 的患者、顺序或分数有变动")
            for arm, col in names.items():
                if (arm, 1) not in store:
                    continue
                p = prediction_vector(table[col], len(df))
                for k in sorted(ALL):
                    _remember(store, arm, k, p[rows(df, {k})], root.name)


def _old_cnn(df, store):
    folder = CACHE / "mask_only"
    if not (folder / "plan.json").exists():
        require(not any(folder.glob("train_*.pt")) or all(store["CNN3", k].p is not None for k in ALL),
                "检测到 08 权重但缺少 plan.json，请一并复制原训练目录，以免重复训练")
        return
    spec = read(folder / "plan.json")
    if (NET / "plan.json").exists():
        require(digest(NET / "plan.json") == read(FIT / "lock.json")["study"]["network_plan"]
                and spec == training_plan(df, "mask_only"), "08 训练版本不匹配")
    else:
        require(all(store["CNN3", k].p is not None for k in ALL)
                and spec["code"] == code_id("controls", "outer"), "请接入原 networks/plan.json")
    for k in sorted(ALL):
        scope = ALL - {k}
        expected = record_keys(df, scope, spec)
        path = folder / f"train_{tag(scope)}.json"
        marker = folder / f"head_{tag(scope)}.json"
        p = None
        if path.exists():
            rec = _checked(path)
            require(all(rec[key] == v for key, v in expected.items()), "08 训练名单或分折不符")
            p = prediction_vector(rec["probability"], len(expected["target"]))
            sha = rec["weights"]
        elif marker.exists():
            rec = read(marker)
            require(rec["source"] == expected, "08 权重来源错误")
            sha = rec["sha"]
        else:
            require(not path.with_suffix(".pt").exists() or store["CNN3", k].p is not None,
                    f"已有 08 第 {k} 折权重但记录不全，请同步对应 JSON")
            continue
        weights = path.with_suffix(".pt")
        _remember(store, "CNN3", k, p, "08", weights if weights.is_file() else None, sha)


def _spec(stamp, arm):
    spec = training_spec(stamp)
    if arm == MEAN:
        spec["pool"] = code_id("mask_pool")
    return spec


def _scan(df, stamp, store, root, label):
    for arm in sorted({a for a, _ in store}):
        expected = _spec(stamp, arm)
        for weights in root.glob(f"*/{arm}/train_*.pt"):
            require((weights.parent / "plan.json").exists(), f"{label} 有权重但缺计划，请恢复同目录 plan.json")
        for path in sorted(root.glob(f"*/{arm}/plan.json")):
            spec = read(path)
            if spec["study"] != stamp:
                continue
            # 已有折可在另一台机器推理，仍核对训练代码、参数、完整折号和逐人名单。
            require(all(spec.get(name) == expected[name] for name in ("params", "code"))
                    and spec.get("pool") == expected.get("pool")
                    and fingerprint(spec)[:16] == path.parent.parent.name, f"{arm} 的训练版本不符")
            for k in sorted(ALL):
                scope = ALL - {k}
                source = dict(arm=arm, **record_keys(df, scope, spec))
                record = path.parent / f"train_{tag(scope)}.json"
                marker = path.parent / f"head_{tag(scope)}.json"
                if not (record.exists() or marker.exists()):
                    require(not record.with_suffix(".pt").exists(),
                            f"{arm} 第 {k} 折权重存在但记录不完整，停止以免重复训练")
                    continue
                rec = _checked(record if record.exists() else marker)
                require(rec["source"] == source, f"{arm} 第 {k} 折训练和留出名单不符")
                p = prediction_vector(rec["probability"], len(source["target"])) if record.exists() else None
                weights = record.with_suffix(".pt")
                require(weights.is_file() or p is not None, f"{arm} 缺少已有权重，请核对目录")
                _remember(store, arm, k, p, label, weights if weights.is_file() else None, rec["weights"])


def _replay_path(study, entry):
    return DEST / "replay" / study.stamp[:16] / entry.arm / f"{entry.k}_{entry.sha}.json"


def prepare(include_mean=False):
    df, refs, stamp = references()
    masks = masks_for("home", df)
    arms = (*ARMS, MEAN) if include_mean else ARMS
    store = {(a, k): Fold(a, k, "new") for a in arms for k in sorted(ALL)}
    if source_mode():
        _old_reports(df, stamp, store)
        _old_cnn(df, store)
        _scan(df, stamp, store, ROOT12 / "training", "12")
    _scan(df, stamp, store, DEST / "training", "study02")
    study = Study(df, refs, masks, stamp, store)
    for entry in store.values():
        if entry.action == "predict":
            replay = _replay_path(study, entry)
            if replay.exists():
                rec = _checked(replay)
                ids = df.id.iloc[study.targets(entry.k)].tolist()
                require(rec["ids"] == ids and rec["weights"] == entry.sha, "回放来源错误")
                entry.p = prediction_vector(rec["probability"], len(ids))
    return study


def inventory(study):
    return pd.DataFrame([dict(arm=e.arm, heldout=e.k, source=e.source, action=e.action,
                              weights=e.path is not None) for e in study.folds.values()])


def _complete(study, entry):
    arm, k = entry.arm, entry.k
    tr, te = rows(study.df, ALL-{k}), study.targets(k)
    ids = study.df.id.iloc[te].tolist()
    if entry.action == "train":
        spec = _spec(study.stamp, arm)
        scope = ALL - {k}
        source = dict(arm=arm, **record_keys(study.df, scope, spec))
        folder = DEST / "training" / fingerprint(spec)[:16] / arm
        bind(folder / "plan.json", spec)
        marker = folder / f"head_{tag(scope)}.json"
        path = folder / f"train_{tag(scope)}.json"
        require(not (marker.exists() or path.exists()), "已检测到新缓存，请重新读取训练计划")
        set_seed(source["seed"])
        y = study.df.label.to_numpy(dtype=int)
        net, loss = (train_mean(study.masks, tr, y) if arm == MEAN else train(arm, study.masks, tr, y))
        weights = path.with_suffix(".pt")
        rec = dict(source=source, loss=loss, weights=save_pt(weights, net.state_dict()))
        write(marker, dict(rec, checksum=fingerprint(rec)))
        entry.path, entry.sha, entry.source = weights, rec["weights"], "study02"
    else:
        net = entry.load()
        path = _replay_path(study, entry)
        rec = dict(ids=ids, weights=entry.sha)
    p = prediction_vector(predict_masks(net, study.masks, te), len(te))
    rec["probability"] = p.tolist()
    write(path, dict(rec, checksum=fingerprint(rec)))
    entry.p = p


def complete(study, *, mean_only=False):
    require(study.stamp == verify_lock(), "基线来源已改变")
    arms = (MEAN,) if mean_only else ARMS
    for arm in arms:
        for k in sorted(ALL):
            entry = study.folds[arm, k]
            print(arm, "留出折", k, entry.source, entry.action, flush=True)
            if entry.p is None:
                _complete(study, entry)
    return inventory(study)
